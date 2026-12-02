"""The frozen reference transform, source-only pairing, and joint distortion gate."""
from __future__ import annotations

import hashlib
import json
import math
from collections import defaultdict
from dataclasses import dataclass

import numpy as np

from .reference_data import HANDS, STUDY, car

BAND = slice(32,121)  # 512 samples at 128 Hz: inclusive 8 to 30 Hz.


@dataclass(frozen=True)
class Fold:
    dataset: str
    number: int
    key: int
    train: tuple[int, ...]
    validation: tuple[int, ...]
    test: tuple[int, ...]
    audited_strength: float
    panel_pin: str | None = None


def audit_hash(role, dataset, fold, *keys):
    value=[STUDY,2042,role,dataset,fold,*keys]
    return hashlib.sha256(json.dumps(value,ensure_ascii=True,separators=(",",":")).encode()).hexdigest()


def folds(config):
    result=[]
    for name,spec in config["datasets"].items():
        subjects=tuple(spec["subjects"])
        if name=="lee2019_mi":
            groups=config["openbmi_folds"]
        else:
            groups=[]
            for sid in subjects:
                ordered=sorted((s for s in subjects if s!=sid),key=lambda s:(audit_hash("split",name,sid,s),s))
                groups.append(dict(test=[sid],validation=sorted(ordered[:math.ceil(.2*len(ordered))])))
        for i,(group,strength) in enumerate(zip(groups,spec["strength"],strict=True),1):
            test=tuple(group["test"])
            validation=tuple(group["validation"])
            train=tuple(sorted(set(subjects)-set(test)-set(validation)))
            if len(train)<2 or len(test)+len(validation)+len(train)!=len(subjects) or set(train+validation+test)!=set(subjects):
                raise ValueError(f"Invalid participant partition: {name}/{i}")
            key=i if name=="lee2019_mi" else test[0]
            result.append(Fold(name,i,key,train,validation,test,strength,group.get("panel_sha256")))
        if sorted(s for g in groups for s in g["test"])!=list(subjects):
            raise ValueError(f"Held-out coverage changed: {name}")
    return tuple(result)


def participant_pools(rows, allowed):
    pools=defaultdict(list)
    for i,row in enumerate(rows):
        sid,label=row["subject"],row["label"]
        if sid not in allowed or label not in (0,1):
            raise ValueError("A non-source trial or invalid class entered a donor pool")
        pools[sid,label].append(i)
    if set(pools)!={(s,c) for s in allowed for c in (0,1)}:
        raise ValueError("A source participant is missing a class")
    return {k:np.asarray(sorted(v,key=lambda i:rows[i]["uid"]),dtype=np.int64) for k,v in pools.items()}


def audit_panels(rows, fold):
    pools=participant_pools(rows,fold.train)

    def sample(group,count,sid,label,role):
        blocks=defaultdict(list)
        for i in group:
            r=rows[i]
            blocks[r["session"],r["run"]].append(i)
        # OpenBMI's audit used integer labels; the four LOSO audits used class names.
        label_key=label if fold.dataset=="lee2019_mi" else HANDS[label]
        keys=sorted(blocks,key=lambda k:(audit_hash(role+"_group",fold.dataset,fold.key,sid,label_key,*k),k))
        for key in keys:
            blocks[key].sort(key=lambda i:(audit_hash(role+"_trial",fold.dataset,fold.key,rows[i]["uid"]),rows[i]["uid"]))
        return [blocks[key][j] for j in range(max(map(len,blocks.values())))
                for key in keys if j<len(blocks[key])][:count]

    size=min(12,min(map(len,pools.values())))
    panel={k:sample(v,size,*k,"calibration") for k,v in pools.items()}
    remain={k:[i for i in v if i not in set(panel[k])] for k,v in pools.items()}
    probe_size=min(2,min(map(len,remain.values())))
    probe={k:sample(v,probe_size,*k,"probe") for k,v in remain.items()} if probe_size else {}
    return panel,probe


def panel_pairs(panel, train):
    return np.asarray([(i,j) for c in (0,1) for a in train for b in train if a!=b
                       for i,j in zip(panel[a,c],panel[b,c],strict=True)],dtype=np.int64)


def spectra(x, cz):
    if x.ndim!=3 or x.shape[-1]!=512 or not 0<=cz<x.shape[1] or not np.isfinite(x).all():
        raise ValueError("Invalid EEG input to reference mixing")
    return np.fft.rfft(np.stack((x,x-x[:,cz:cz+1]),axis=1),axis=-1)


def pair_outputs(u, donor, cz, strength, cap=.2, tolerance=1e-12, matched=False):
    """Return both outputs and measured distortions; shared fallback is applied once."""
    u=np.asarray(u,dtype=np.float64)
    donor=np.asarray(donor,dtype=np.float64)
    if donor.shape!=u.shape or not 0<=strength<=1:
        raise ValueError("Mismatched pair shape or invalid augmentation coefficient")
    f,g=spectra(u,cz),spectra(donor,cz)
    norm=np.linalg.norm(u,axis=(1,2))
    donor_norm=np.linalg.norm(donor,axis=(1,2))
    if np.any(norm<=0) or np.any(donor_norm<=0) or not np.isfinite(norm).all() or not np.isfinite(donor_norm).all():
        raise ValueError("Invalid source pair energy")
    original=np.broadcast_to(u[:,None],(len(u),2,*u.shape[1:]))
    if strength==0:
        zero=np.zeros((len(u),2))
        return original.copy(),zero,zero,np.zeros(len(u),dtype=bool)
    inside=f[...,BAND]
    f[...,BAND]=((1-strength)*np.abs(inside)+strength*np.abs(g[...,BAND]))*np.exp(1j*np.angle(inside))
    candidates=car(np.fft.irfft(f,n=512,axis=-1))
    delta=candidates-original
    attempted=np.linalg.norm(delta,axis=(2,3))/norm[:,None]
    if not np.isfinite(attempted).all():
        raise ValueError("Nonfinite augmentation distortion")
    rejected=attempted.max(axis=1)>cap+tolerance
    if matched:
        dmin=attempted.min(axis=1)
        scale=np.divide(dmin[:,None],attempted,out=np.zeros_like(attempted),
                        where=(dmin[:,None]>tolerance)&(~rejected[:,None]))
        candidates=original+scale[:,:,None,None]*delta
    delivered=np.where(rejected[:,None,None,None],original,candidates)
    actual=np.linalg.norm(delivered-original,axis=(2,3))/norm[:,None]
    if actual.max(initial=0.)>cap+tolerance or (matched and np.any(np.abs(actual[:,0]-actual[:,1])>tolerance)):
        raise ValueError("Delivered augmentation violates its distortion contract")
    return delivered,attempted,actual,rejected


def source_strength(x, rows, cz, fold, config):
    panel,probe=audit_panels(rows,fold)
    indices=sorted(i for ids in panel.values() for i in ids)
    digest=hashlib.sha256(json.dumps(sorted(rows[i]["uid"] for i in indices),separators=(",",":")).encode()).hexdigest()
    if fold.panel_pin and digest!=fold.panel_pin:
        raise ValueError(f"Source panel identity differs from the audit: {fold.dataset}/{fold.key}")
    pairs=panel_pairs(panel,fold.train)
    fs=spectra(x[indices],cz)[...,BAND].copy()
    norms=np.linalg.norm(x[indices],axis=(1,2))
    if np.any(norms<=0) or not np.isfinite(norms).all():
        raise ValueError("Invalid energy in the strength panel")
    index={k:v for v,k in enumerate(indices)}
    cap,tolerance=config["distortion_cap"],config["tolerance"]
    worst=0.
    for offset in range(0,len(pairs),32):
        p=pairs[offset:offset+32]
        a,b=([index[j] for j in p[:,side]] for side in (0,1))
        f,g=fs[a],fs[b]
        # Parseval with non-DC, non-Nyquist bins. The perturbation is linear in strength.
        perturbation=car((np.abs(g)-np.abs(f))*np.exp(1j*np.angle(f)))
        d=np.sqrt((2/512)*np.sum(np.abs(perturbation)**2,axis=(2,3)))/norms[a,None]
        worst=max(worst,float(d.max()))
    grid={str(value):value*worst for value in config["strength_grid"]}
    strength=max((v for v in config["strength_grid"] if grid[str(v)]<=cap+tolerance),default=0.)
    if strength!=fold.audited_strength:
        raise ValueError(f"Strength replay differs for {fold.dataset}/{fold.key}: {strength} versus {fold.audited_strength}")
    result=dict(strength=strength,panel_sha256=digest,panel_pairs=len(pairs),
                panel_trial_uids=[rows[i]["uid"] for i in indices],candidate_max=grid,
                probe_pairs=0,probe_fallbacks=0,max_delivered_probe=0.)
    if probe:
        for group in np.array_split(panel_pairs(probe,fold.train),max(1,math.ceil(len(panel_pairs(probe,fold.train))/32))):
            _,_,actual,rejected=pair_outputs(x[group[:,0]],x[group[:,1]],cz,strength,cap,tolerance)
            result["probe_pairs"]+=len(group)
            result["probe_fallbacks"]+=int(rejected.sum())
            result["max_delivered_probe"]=max(result["max_delivered_probe"],float(actual.max()))
    return result


def schedule(rows, fold, seed, epoch, chance):
    pools=participant_pools(rows,fold.train)
    n=len(rows)
    rng=np.random.default_rng(int(audit_hash("recipient",fold.dataset,fold.key,seed,epoch)[:16],16))
    aug=np.random.default_rng(int(audit_hash("augmentation",fold.dataset,fold.key,seed,epoch)[:16],16))
    subjects=rng.choice(fold.train,n)
    classes=rng.integers(0,2,n)
    recipients=np.array([rng.choice(pools[s,c]) for s,c in zip(subjects,classes,strict=True)],dtype=np.int64)
    donors=np.full(n,-1,dtype=np.int64)
    other={s:tuple(t for t in fold.train if t!=s) for s in fold.train}
    for i in np.flatnonzero(aug.random(n)<chance):
        donors[i]=aug.choice(pools[aug.choice(other[subjects[i]]),classes[i]])
    return recipients,donors
