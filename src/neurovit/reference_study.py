"""Paired source-only reference-augmentation training and reporting."""
from __future__ import annotations

import hashlib
import json
import os
import platform
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path

import numpy as np

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
import scipy
import torch

from .model import NeuroViT,NeuroViTConfig
from .reference_augmentation import folds,pair_outputs,schedule,source_strength
from .reference_data import sha_file,sha_json,write_json
from .training import TrainingConfig,_loader,_predict,_train_epoch,seed_everything


def metrics(y,p):
    recalls=[float((p[y==c]==c).mean()) for c in (0,1) if np.any(y==c)]
    if len(recalls)!=2 or len(y)!=len(p):
        raise ValueError("Scoring requires both classes and aligned predictions")
    return dict(accuracy=float((y==p).mean()),balanced_accuracy=sum(recalls)/2,
                recall_left=recalls[0],recall_right=recalls[1],worst_class_recall=min(recalls),
                recall_gap=abs(recalls[0]-recalls[1]),one_class_collapse=bool(np.unique(p).size==1))


def parts(data,fold,config):
    subjects=data.subjects
    tr,va,te=tuple(np.flatnonzero(np.isin(subjects,group)) for group in (fold.train,fold.validation,fold.test))
    if len(tr)+len(va)+len(te)!=len(subjects):
        raise ValueError("Split must partition the complete eligible cohort")
    if fold.dataset=="lee2019_mi":
        if [len(tr),len(va),len(te)]!=config["openbmi_folds"][fold.number-1]["counts"]:
            raise ValueError("OpenBMI partition counts differ from the audit")
    return tr,va,te


def normalizer(x):
    if not np.isfinite(x).all():
        raise ValueError("Nonfinite source training trials")
    return x.mean(axis=(0,2),keepdims=True),np.maximum(x.std(axis=(0,2),keepdims=True),1e-6)


def normalize(x, mean, scale):
    z=((x-mean)/scale).astype(np.float32)
    if not np.isfinite(z).all():
        raise ValueError("Nonfinite normalized EEG")
    return z


def array_digest(*arrays):
    h=hashlib.sha256()
    for a in arrays:
        a=np.ascontiguousarray(a)
        h.update(f"{a.dtype}|{a.shape}|".encode())
        h.update(memoryview(a).cast("B"))
    return h.hexdigest()


def model_state(model):
    return {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}


def state_digest(state):
    return array_digest(*(state[k].numpy() for k in sorted(state)))


def batches(x, rows, labels, cz, recipients, donors, strength, mean, scale, condition, config, device, exposure):
    batch=config["batch_size"]
    for i in range(0,len(recipients),batch):
        r=recipients[i:i+batch]
        d=donors[i:i+batch]
        xx=x[r].copy()
        chosen=np.flatnonzero(d>=0) if condition!="real_car" else np.empty(0,dtype=int)
        if len(chosen):
            a,b=r[chosen],d[chosen]
            if np.any(labels[a]!=labels[b]) or any(rows[j]["subject"]==rows[k]["subject"] for j,k in zip(a,b,strict=True)):
                raise ValueError("Invalid runtime donor pair")
            matched=condition.endswith("_matched")
            out,attempted,actual,reject=pair_outputs(xx[chosen],x[b],cz,strength,
                        config["distortion_cap"],config["tolerance"],matched)
            arm=int(condition.startswith("cz_"))
            xx[chosen]=out[:,arm]
            for k,recipient in enumerate(a):
                key=f'{rows[recipient]["subject"]}:{labels[recipient]}'
                e=exposure.setdefault(key,dict(attempted=0,fallback=0,effective=0,
                          match_zero=0,attempted_max=[0.,0.],delivered_max=[0.,0.],delivered_sum=[0.,0.]))
                e["attempted"]+=1
                e["fallback"]+=int(reject[k])
                e["effective"]+=int(actual[k,arm]>config["tolerance"])
                e["match_zero"]+=int(matched and not reject[k] and attempted[k].min()<=config["tolerance"])
                for j in (0,1):
                    e["attempted_max"][j]=max(e["attempted_max"][j],float(attempted[k,j]))
                    e["delivered_max"][j]=max(e["delivered_max"][j],float(actual[k,j]))
                    e["delivered_sum"][j]+=float(actual[k,j])
        x_batch=torch.from_numpy(normalize(xx,mean,scale))
        y_batch=torch.from_numpy(labels[r])
        if device.type=="cuda":
            x_batch,y_batch=x_batch.pin_memory(),y_batch.pin_memory()
        yield x_batch,y_batch


def validation_score(model, loader, y, subjects, device, decision_threshold):
    _,probs=_predict(model,loader,device)
    # Keep the exact-threshold convention identical to _predict: a 0.5 tie is
    # class 0, while only a probability strictly above 0.5 is class 1.
    pred=probs[:,1]>decision_threshold
    return float(np.mean([metrics(y[subjects==s],pred[subjects==s])["balanced_accuracy"]
                          for s in np.unique(subjects)]))


def fit_source(x, rows, vx, vy, vs, cz, fold, seed, strength, mean, scale, condition, config, device, epochs=None):
    """Only training and source-validation inputs are accepted by this fitting API."""
    if set(vs.tolist())!=set(fold.validation):
        raise ValueError("Non-validation participants entered checkpoint selection")
    if condition not in (*config["conditions"],*config["matched_conditions"]):
        raise ValueError(f"Unknown condition {condition}")
    if (config["checkpoint_metric"]!="participant_macro_balanced_accuracy"
            or config["checkpoint_tie_break"]!="earliest_epoch"):
        raise ValueError("Frozen checkpoint-selection rule changed")
    labels=np.array([r["label"] for r in rows],dtype=np.int64)
    seed_everything(seed)
    if device.type=="cuda" and hasattr(torch.backends.cuda,"enable_cudnn_sdp"):
        torch.backends.cuda.enable_cudnn_sdp(False)
    model_config=NeuroViTConfig(**config["model"])
    model=NeuroViT(model_config).to(device)
    model.config.validate_input_shape(x.shape[1],x.shape[2])
    initial=state_digest(model_state(model))
    optimizer_config=config["optimizer"]
    if optimizer_config["name"]!="AdamW":
        raise ValueError("Frozen reference study requires the AdamW optimizer")
    optimizer=torch.optim.AdamW(
        model.parameters(),
        lr=optimizer_config["learning_rate"],
        weight_decay=optimizer_config["weight_decay"],
        betas=tuple(optimizer_config["betas"]),
        eps=optimizer_config["epsilon"],
    )
    amp=device.type=="cuda" and config["mixed_precision_on_cuda"]
    # Hold the common scale constant over this study's fixed update budget.
    scaler=torch.amp.GradScaler("cuda",enabled=amp,init_scale=config["amp_initial_scale"],growth_interval=2**30)
    vloader=_loader(vx,None,config["batch_size"],False,seed)
    best,best_score,best_epoch=None,-1.,0
    history,exposure,schedule_hashes=[],{},[]
    budget=config["epochs"] if epochs is None else epochs
    for epoch in range(1,budget+1):
        r,d=schedule(rows,fold,seed,epoch,config["augmentation_probability"])
        schedule_hashes.append(array_digest(r,d))
        counts=dict(attempted=0,applied=0,skipped=0)
        iterator=batches(x,rows,labels,cz,r,d,strength,mean,scale,condition,config,device,exposure)
        training_config=TrainingConfig(gradient_clip_norm=optimizer_config["gradient_clip_norm"])
        loss=_train_epoch(model,iterator,optimizer,scaler,device,training_config,amp,counts)
        if counts["skipped"] or counts["applied"]!=(len(x)+config["batch_size"]-1)//config["batch_size"]:
            raise FloatingPointError("Optimizer update budget changed; matched run must stop before scoring")
        score=validation_score(model,vloader,vy,vs,device,config["decision_threshold"])
        history.append(dict(epoch=epoch,source_loss=loss,source_validation_ba=score,updates=counts))
        if score>best_score:
            best,best_score,best_epoch=model_state(model),score,epoch
        if epochs is None and (epoch==1 or epoch%5==0):
            print(f"{fold.dataset}/{fold.key} seed {seed} {condition} epoch {epoch}/{budget}",flush=True)
    return best,dict(initial_sha256=initial,checkpoint_sha256=state_digest(best),selected_epoch=best_epoch,
                     model_config=asdict(model_config),optimizer=optimizer_config,
                     decision_threshold=config["decision_threshold"],
                     normalizer_sha256=array_digest(mean,scale),schedule_sha256=sha_json(schedule_hashes),
                     epoch_schedule_hashes=schedule_hashes,history=history,augmentation=exposure)


def atomic_npz(path, **arrays):
    stage=path.with_suffix(".npz.tmp")
    with stage.open("wb") as handle:
        np.savez_compressed(handle,**arrays)
        handle.flush()
        os.fsync(handle.fileno())
    stage.replace(path)


def runtime_identity(config, pins, device):
    package=Path(__file__).parent
    names=("__init__.py","model.py","training.py","protocol.py","data.py","evaluation.py",
           "reference_data.py","reference_augmentation.py","reference_study.py","reference_preflight.py")
    code={name:sha_file(package/name) for name in names}
    project=package.parents[1]
    operational_names=("scripts/run_reference_study.py","scripts/reference_parallel.py",
                       "scripts/reference_diagnostics.py","scripts/reference_reporting.py",
                       "docs/reference_analysis_plan.md")
    operational={name:sha_file(project/name) for name in operational_names}
    versions=dict(python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,
                  torch=torch.__version__,cuda=torch.version.cuda,device=str(device),
                   cudnn=torch.backends.cudnn.version(),
                   gpu=torch.cuda.get_device_name(device) if device.type=="cuda" else None)
    return dict(config_sha256=sha_json(config),inputs=pins,code=code,
                operational_code=operational,environment=versions)


class ReferenceStudy:
    def __init__(self,config,pins,load_dataset,result_root,device):
        self.config=config
        self.pins=pins
        self.load_dataset=load_dataset
        self.device=torch.device(device)
        self.folds=folds(config)
        self.jobs=tuple((f,s) for f in self.folds for s in config["seeds"])
        self.identity=runtime_identity(config,pins,self.device)
        self.root=Path(result_root)/sha_json(self.identity)[:16]

    def conditions(self,fold):
        c=self.config["conditions"]
        return c+self.config["matched_conditions"] if fold.dataset=="bnci2014_001" else c

    def folder(self,fold,seed):
        return self.root/fold.dataset/f"fold_{fold.key:02d}"/f"seed_{seed}"

    def preflight_inputs(self):
        """Read and replay all 32 source panels; never fit a model."""
        findings={}
        for f in self.folds:
            data=self.load_dataset(f.dataset)
            tr,va,te=parts(data,f,self.config)
            sr=tuple(data.rows[i] for i in tr)
            choice=source_strength(data.X[tr],sr,data.channels.index("Cz"),f,self.config)
            findings[f"{f.dataset}/{f.key}"]=dict(fold=asdict(f),counts=[len(tr),len(va),len(te)],selection=choice)
            print(f"{f.dataset}/{f.key} source panel verified: strength {choice['strength']}",flush=True)
        return findings

    def verified(self,fold,seed):
        folder=self.folder(fold,seed)
        path=folder/"complete.json"
        if not path.is_file():
            return None
        marker=json.loads(path.read_bytes())
        expected={"predictions.npz","report.json"}|{f"{c}.pt" for c in self.conditions(fold)}
        if marker["identity"]!=sha_json(self.identity) or set(marker["hashes"])!=expected:
            raise ValueError(f"Foreign or incomplete paired artifacts: {folder}")
        if any(sha_file(folder/n)!=h for n,h in marker["hashes"].items()):
            raise ValueError(f"Artifact hash mismatch: {folder}")
        report=json.loads((folder/"report.json").read_bytes())
        if report["fold"]["dataset"]!=fold.dataset or report["fold"]["key"]!=fold.key or report["seed"]!=seed:
            raise ValueError(f"Report partition or seed mismatch: {folder}")
        return report

    def run_job(self,fold,seed):
        folder=self.folder(fold,seed)
        folder.mkdir(parents=True,exist_ok=True)
        started=dict(fold=asdict(fold),seed=seed,identity=sha_json(self.identity))
        attempt=folder/f"attempt_{len(list(folder.glob('attempt_*.json')))+1:03d}.json"
        write_json(attempt,dict(status="running",**started))
        try:
            report=self._run_job(folder,fold,seed)
            write_json(attempt,dict(status="complete",**started))
        except BaseException as exc:
            write_json(attempt,dict(status="failed",error=f"{type(exc).__name__}: {exc}",**started))
            raise
        return report

    def _run_job(self,folder,fold,seed):
        data=self.load_dataset(fold.dataset)
        tr,va,te=parts(data,fold,self.config)
        rows=tuple(data.rows[i] for i in tr)
        x=data.X[tr]
        cz=data.channels.index("Cz")
        strength=source_strength(x,rows,cz,fold,self.config)
        mean,scale=normalizer(x)
        vx=normalize(data.X[va],mean,scale)
        vy,vs=data.labels(va),data.subjects[va]
        trained={}
        for condition in self.conditions(fold):
            best,record=fit_source(x,rows,vx,vy,vs,cz,fold,seed,strength["strength"],mean,scale,
                                   condition,self.config,self.device)
            trained[condition]=record
            tmp=folder/f"{condition}.pt.tmp"
            torch.save(best,tmp)
            tmp.replace(folder/f"{condition}.pt")
        if len({(r["initial_sha256"],r["schedule_sha256"],r["normalizer_sha256"]) for r in trained.values()})!=1:
            raise ValueError("Paired conditions differ in initialization, recipient schedule, or normalization")
        del x,vx
        prediction_inputs=_loader(normalize(data.X[te],mean,scale),None,self.config["batch_size"],False,seed)
        predictions=dict(target_rows=te)
        model=NeuroViT(NeuroViTConfig(**self.config["model"])).to(self.device)
        for condition in self.conditions(fold):
            model.load_state_dict(torch.load(folder/f"{condition}.pt",map_location="cpu",weights_only=True))
            _,p=_predict(model,prediction_inputs,self.device)
            predictions[condition]=p
        artifact=folder/"predictions.npz"
        atomic_npz(artifact,**predictions)
        frozen_hash=sha_file(artifact)
        # Target labels are first indexed for scoring after every condition is durably sealed.
        y=data.labels(te)
        meta=[data.rows[i] for i in te]
        per_subject=score_predictions(
            y,meta,predictions,self.conditions(fold),fold.dataset,self.config["decision_threshold"]
        )
        report=dict(fold=asdict(fold),seed=seed,counts=[len(tr),len(va),len(te)],strength=strength,
                    training=trained,participant_metrics=per_subject,predictions_sha256=frozen_hash)
        write_json(folder/"report.json",report)
        hashes={n:sha_file(folder/n) for n in ("report.json",*(f"{c}.pt" for c in self.conditions(fold)))}
        hashes["predictions.npz"]=frozen_hash
        write_json(folder/"complete.json",dict(identity=sha_json(self.identity),hashes=hashes))
        return report


def score_predictions(y,meta,predictions,conditions,dataset,decision_threshold=.5):
    subjects=np.array([r["subject"] for r in meta])
    if any(len(predictions[c])!=len(y) for c in conditions):
        raise ValueError("Frozen predictions and score labels have different lengths")
    result={}
    for sid in np.unique(subjects):
        idx=np.flatnonzero(subjects==sid)
        subject={}
        for c in conditions:
            probs=predictions[c]
            if probs.shape!=(len(y),2) or not np.isfinite(probs).all() or np.any((probs<0)|(probs>1)) or not np.allclose(probs.sum(1),1,atol=1e-6):
                raise ValueError("Invalid frozen prediction probabilities")
            pred=probs[:,1]>decision_threshold
            scores=metrics(y[idx],pred[idx])
            if dataset=="dreyer2023c":
                scores["recording_phase"]={}
                for phase,selected in (("acquisition",[0,1]),("feedback",[2,3,4,5])):
                    p=np.array([i for i in idx if meta[i]["run"] in selected])
                    scores["recording_phase"][phase]=dict(trials=len(p),**metrics(y[p],pred[p]))
            subject[c]=scores
        result[str(int(sid))]=subject
    return result


def comparisons(conditions):
    pairs=[("cz_mix","car_mix"),("car_mix","real_car"),("cz_mix","real_car")]
    if "cz_matched" in conditions:
        pairs.append(("cz_matched","car_matched"))
    return pairs


def bootstrap_wcr(y,sessions,predictions,count,rng):
    """Shared resampling indices across all conditions and seeds for one person."""
    session_groups=tuple(sorted(set(sessions)))
    class_recall=[]
    for c in (0,1):
        groups=[np.flatnonzero((sessions==s)&(y==c)) for s in session_groups]
        if any(not len(g) for g in groups):
            raise ValueError("Missing participant/session/class resampling stratum")
        total=sum(map(len,groups))
        values=np.zeros((*predictions.shape[:2],count),dtype=np.float64)
        for g in groups:
            rows=rng.choice(g,size=(count,len(g)),replace=True)
            values+=(predictions[...,rows]==c).sum(axis=-1)
        class_recall.append(values/total)
    return np.minimum(*class_recall).mean(axis=0)


def report_study(study):
    """Verify artifacts, then score complete datasets with paired descriptive summaries."""
    by_dataset={}
    for name,spec in study.config["datasets"].items():
        jobs=[(f,s) for f,s in study.jobs if f.dataset==name]
        found=[(f,s,study.verified(f,s)) for f,s in jobs]
        missing=[dict(fold=f.key,seed=s) for f,s,r in found if r is None]
        if missing:
            by_dataset[name]=dict(role=spec["role"],complete=False,missing=missing)
            continue
        data=study.load_dataset(name)
        rng=np.random.default_rng(study.config["bootstrap_seed"])
        reps=study.config["bootstrap_replicates"]
        results={}
        aggregate=defaultdict(list)
        fold_summaries={}
        for f in (f for f in study.folds if f.dataset==name):
            conditions=study.conditions(f)
            te=parts(data,f,study.config)[-1]
            meta=[data.rows[i] for i in te]
            y=data.labels(te)
            sessions=np.array([r["session"] for r in meta])
            subjects=data.subjects[te]
            values=[]
            seed_metrics={}
            for _,s,run in (entry for entry in found if entry[0]==f):
                file=study.folder(f,s)/"predictions.npz"
                with np.load(file,allow_pickle=False) as saved:
                    if set(saved.files)!={"target_rows",*conditions} or not np.array_equal(saved["target_rows"],te):
                        raise ValueError("Target rows differ from the frozen participant split")
                    p={c:saved[c] for c in conditions}
                verified_metrics=score_predictions(
                    y,meta,p,conditions,name,study.config["decision_threshold"]
                )
                if verified_metrics!=run["participant_metrics"] or sha_file(file)!=run["predictions_sha256"]:
                    raise ValueError("Stored scoring differs from frozen predictions")
                seed_metrics[str(s)]=verified_metrics
                threshold=study.config["decision_threshold"]
                values.append(np.stack([p[c][:,1]>threshold for c in conditions]))
            values=np.stack(values)
            fold_deltas=defaultdict(list)
            for sid in f.test:
                i=np.flatnonzero(subjects==sid)
                seed_rows={s:m[str(sid)] for s,m in seed_metrics.items()}
                draws=bootstrap_wcr(y[i],sessions[i],values[...,i],reps,rng)
                deltas={}
                for a,b in comparisons(conditions):
                    k=f"{a}_minus_{b}"
                    d=float(np.mean([m[a]["worst_class_recall"]-m[b]["worst_class_recall"] for m in seed_rows.values()]))
                    samples=100*(draws[conditions.index(a)]-draws[conditions.index(b)])
                    deltas[k]=dict(delta_pp=100*d,fixed_prediction_trial_band_pp=np.percentile(samples,[2.5,97.5]).tolist())
                    aggregate[k].append((100*d,samples))
                    fold_deltas[k].append(100*d)
                results[str(sid)]=dict(fold=f.key,per_seed=seed_rows,paired=deltas)
            fold_summaries[str(f.key)]={k:float(np.mean(v)) for k,v in fold_deltas.items()}
        summaries={}
        for k,items in aggregate.items():
            scores,samples=zip(*items,strict=True)
            summaries[k]=dict(mean_pp=float(np.mean(scores)),median_pp=float(np.median(scores)),
                 min_pp=min(scores),max_pp=max(scores),favor_c_first=sum(x>0 for x in scores),
                 ties=sum(x==0 for x in scores),favor_c_second=sum(x<0 for x in scores),
                 fixed_prediction_trial_band_pp=np.percentile(np.mean(samples,axis=0),[2.5,97.5]).tolist())
        by_dataset[name]=dict(role=spec["role"],complete=True,participant_results=results,
                             fold_means_pp=fold_summaries,summary=summaries)
    report=dict(identity=study.identity,primary_dataset="lee2019_mi",primary_contrast="cz_mix_minus_car_mix",
                complete=all(r["complete"] for r in by_dataset.values()),datasets=by_dataset,
                uncertainty="Fixed-prediction paired trial resampling conditional on the fitted models")
    study.root.mkdir(parents=True,exist_ok=True)
    write_json(study.root/"study_report.json",report)
    return report
