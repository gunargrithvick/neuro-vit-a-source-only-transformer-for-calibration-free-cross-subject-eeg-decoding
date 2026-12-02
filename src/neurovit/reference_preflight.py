"""Bounded validation of the integrated pipeline. No real target scoring."""
from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np

from .reference_augmentation import Fold,audit_hash,pair_outputs,participant_pools
from .reference_data import Prepared,car,write_json
from .reference_study import ReferenceStudy,fit_source,normalizer,normalize,parts,bootstrap_wcr


def require(condition,message):
    if not condition:
        raise ValueError(message)


def prove_real_gate(data,fold,config):
    # This source group supplied the single one-sided fallback in the prior stress audit.
    require(fold.audited_strength==.025 and config["distortion_cap"]==.2,
            "The frozen OpenBMI gate fixture no longer matches the study configuration")
    tr=parts(data,fold,config)[0]
    rows=tuple(data.rows[i] for i in tr)
    pools=participant_pools(rows,fold.train)
    pairs=[]
    for i in pools[4,0]:
        for other in fold.train:
            if other!=4:
                choices=pools[other,0]
                j=int(audit_hash("stress_donor",fold.dataset,fold.key,rows[i]["uid"],other),16)%len(choices)
                pairs.append((tr[i],tr[choices[j]]))
    hits=[]
    for start in range(0,len(pairs),24):
        pair=np.asarray(pairs[start:start+24])
        u=data.X[pair[:,0]]
        out,attempted,actual,reject=pair_outputs(
            u,data.X[pair[:,1]],data.channels.index("Cz"),fold.audited_strength,
            config["distortion_cap"],config["tolerance"]
        )
        cap=config["distortion_cap"]+config["tolerance"]
        mask=(attempted[:,0]<=cap)&(attempted[:,1]>cap)
        for i in np.flatnonzero(mask):
            require(reject[i] and not actual[i].any() and np.array_equal(out[i,0],u[i])
                    and np.array_equal(out[i,1],u[i]),"Shared gate did not restore the original trial")
            hits.append(dict(recipient=data.rows[pair[i,0]]["uid"],donor=data.rows[pair[i,1]]["uid"],
                             attempted_distortion=attempted[i].tolist()))
    require(len(hits)==1,"Previously audited one-sided OpenBMI gate event was not reproduced")
    return hits[0]


def source_smoke(study,key):
    fold=next(f for f in study.folds if f.dataset==key)
    data=study.load_dataset(key)
    tr,va,_=parts(data,fold,study.config)
    def sample(idx):
        groups={}
        for i in idx:
            row=data.rows[i]
            groups.setdefault((row["subject"],row["label"]),[]).append(i)
        return np.array([i for group in groups.values() for i in group[:3]])
    tr,va=sample(tr),sample(va)
    x=data.X[tr]
    rows=tuple(data.rows[i] for i in tr)
    mean,scale=normalizer(x)
    vx=normalize(data.X[va],mean,scale)
    cz=data.channels.index("Cz")
    records={}
    if key=="bnci2014_001":
        a,b=[next(i for i,row in enumerate(rows) if row["subject"]==s and row["label"]==0)
             for s in fold.train[:2]]
        z,_,actual,reject=pair_outputs(x[[a]],x[[b]],cz,fold.audited_strength,matched=True)
        require(not reject[0] and actual.min()>0 and abs(actual[0,0]-actual[0,1])<=1e-12
                and np.isfinite(z).all(),"IV-2a real matched-distortion replay failed")
    for c in study.conditions(fold):
        _,record=fit_source(x,rows,vx,data.labels(va),data.subjects[va],cz,fold,42,
                            fold.audited_strength,mean,scale,c,study.config,study.device,epochs=1)
        records[c]=record
    require(len({(r["initial_sha256"],r["schedule_sha256"],r["normalizer_sha256"]) for r in records.values()})==1,
            "Source-only smoke failed paired initialization or schedule")
    print(key,"bounded source-only smoke verified",flush=True)
    return dict(training_trials=len(tr),validation_trials=len(va),conditions=records)


def synthetic_isolation(study):
    cfg={**study.config,"epochs":1,"batch_size":4,"seeds":[42],
         "datasets":{"synthetic":dict(subjects=[1,2,3,4],strength=[1.]*4,role="test")},
         "bootstrap_replicates":20}
    f=Fold("synthetic",1,4,(1,2),(3,),(4,),1.)
    base=car(np.random.default_rng(3042).normal(size=(2,3,512)))
    x=np.stack([base[c]*(1+s*.005+j*.0001) for s in range(1,5) for c in (0,1) for j in (0,1)])
    rows=tuple(dict(uid=[s,c,j],subject=s,label=c,session=0,run=0)
               for s in range(1,5) for c in (0,1) for j in (0,1))
    zero,_,actual,rejected=pair_outputs(x[:2],x[4:6],1,0.)
    require(not actual.any() and not rejected.any() and np.array_equal(zero[:,0],x[:2])
            and np.array_equal(zero[:,1],x[:2]),"Zero strength must be an exact bypass")
    mutated=x.copy()
    mutated[-4:]*=7
    altered=rows[:-4]+tuple({**r,"label":1-r["label"]} for r in rows[-4:])
    outcomes=[]
    study.root.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="synthetic_preflight_",dir=study.root) as scratch:
        for i,(signal,events) in enumerate(((x,rows),(mutated,altered))):
            folder=Path(scratch)/str(i)
            folder.mkdir()

            class Spy(Prepared):
                def labels(self,indices):
                    if np.any(np.asarray(indices)>=12):
                        seal=folder/"predictions.npz"
                        require(seal.is_file(),"Held-out labels accessed before durable prediction seal")
                        with np.load(seal,allow_pickle=False) as artifact:
                            require(set(artifact.files)=={"target_rows",*cfg["conditions"]},
                                    "Prediction seal must contain no target labels")
                    return super().labels(indices)

            synthetic=Spy(signal,events,("C3","Cz","C4"),{})
            runner=ReferenceStudy(cfg,{},lambda _:synthetic,folder,study.device)
            outcomes.append(runner._run_job(folder,f,42))
    first,second=outcomes
    require(first["strength"]==second["strength"] and first["training"]==second["training"],
            "Held-out waveform/label changes affected source fitting")
    y=np.array([0,0,1,1])
    labels=np.broadcast_to(y,(3,3,4))
    draws=bootstrap_wcr(y,np.array([0,0,0,0]),labels,20,np.random.default_rng(1042))
    require(np.array_equal(draws,np.ones((3,20))),"Paired bootstrap sanity check failed")
    return dict(held_out_waveforms_and_labels_mutated=True,fit_invariance_verified=True,
                seal_verified=True,zero_strength_exact=True,paired_bootstrap_checked=True)


def run_preflight(study):
    expected=sum(len(study.conditions(f)) for f,_ in study.jobs)
    require(len(study.folds)==32 and len(study.jobs)==96 and expected==342,
            "Frozen study plan counts changed")
    replay=study.preflight_inputs()
    primary=study.folds[0]
    require(primary.dataset=="lee2019_mi","OpenBMI must be the primary evaluation")
    fallback=prove_real_gate(study.load_dataset(primary.dataset),primary,study.config)
    smoke={key:source_smoke(study,key) for key in study.config["datasets"]}
    invariance=synthetic_isolation(study)
    proof=dict(passed=True,identity=study.identity,verified_folds=len(replay),
               planned_fits=expected,source_panel_replay=replay,real_one_sided_fallback=fallback,
               bounded_source_smoke=smoke,synthetic_controls=invariance,real_target_scores_computed=False)
    write_json(study.root/"preflight.json",proof)
    return proof
