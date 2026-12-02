"""Prepare the five frozen reference-mixing cohorts from verified source recordings."""
from __future__ import annotations

import csv
import hashlib
import json
import math
import os
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.io import loadmat
from scipy.signal import butter, resample_poly, sosfiltfilt

STUDY = "reference_amplitude_mixing"
HANDS = ("left_hand", "right_hand")
IV_CHANNELS = tuple("Fz FC3 FC1 FCz FC2 FC4 C5 C3 C1 Cz C2 C4 C6 CP3 CP1 CPz CP2 CP4 P1 Pz P2 POz".split())


def sha_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024**2), b""):
            digest.update(block)
    return digest.hexdigest()


def sha_json(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=True, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def write_json(path, value):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="\n") as out:
        json.dump(value, out, indent=2, allow_nan=False)
        out.write("\n")
        out.flush()
        os.fsync(out.fileno())
    tmp.replace(path)


def car(signal):
    return signal - signal.mean(axis=-2, keepdims=True)


@lru_cache(maxsize=8)
def bandpass(rate):
    return butter(4, (4, 38), btype="bandpass", fs=rate, output="sos")


def preprocess(window, rate, cz):
    """Process a six-second window with real context, returning CAR in float64."""
    x = np.asarray(window, dtype=np.float64, order="C")
    if x.ndim != 2 or x.shape[1] != 6 * rate or not np.isfinite(x).all() or np.ptp(x[cz, rate:5*rate]) == 0:
        raise ValueError("Invalid guarded EEG window or unusable Cz")
    x = sosfiltfilt(bandpass(rate), x, axis=-1, padtype="odd", padlen=27)
    divisor = math.gcd(rate, 128)
    x = resample_poly(x, 128 // divisor, rate // divisor, axis=-1,
                      window=("kaiser", 5.), padtype="constant", cval=0.)
    if x.shape[1] != 768:
        raise ValueError("Guarded resampling did not produce 768 samples")
    u = car(x[:, 128:640])
    energy = np.linalg.norm(u)
    if not np.isfinite(energy) or energy == 0 or np.linalg.norm(car(u-u[cz:cz+1])-u) / energy > 1e-12:
        raise ValueError("Invalid CAR energy or reference round trip")
    return u


def event(uid, sid, session, run, label, onset, path, reason=None, flags=None):
    return dict(uid=list(uid), subject=int(sid), session=session, run=run, label=int(label),
                native_onset=int(onset), source=path, exclusion=reason, flags=flags or {})


def plateau_values(channel):
    starts = np.flatnonzero(np.r_[True, channel[1:] != channel[:-1], True])
    return channel[starts[:-1]], np.diff(starts)


def openbmi_screen(window, names):
    lo, hi = window.min(axis=1), window.max(axis=1)
    failures = {names[i]: "flat_six_seconds" for i in np.flatnonzero(lo == hi)}
    for i in np.flatnonzero((lo <= -3276.699) | (hi >= 3276.699)):
        values, lengths = plateau_values(window[i])
        for rail in (-3276.8, -3276.7, 3276.7):
            hits = (np.abs(values - rail) <= .001) & (lengths >= 100)
            if hits.any():
                failures[names[i]] = [rail, int(lengths[hits].max())]
    cz = names.index("Cz")
    _, lengths = plateau_values(window[cz])
    if lengths.max() >= 1000 and "Cz" not in failures:
        failures["Cz"] = "reference_plateau"
    return failures, float((hi-lo).max())


def openbmi_record(path, relative, sid, session):
    d = loadmat(path, variable_names=["EEG_MI_train"], squeeze_me=True,
                struct_as_record=False, verify_compressed_data_integrity=True)["EEG_MI_train"]
    names = tuple(d.chan.tolist())
    starts, labels, x = d.t, d.y_dec, d.x
    if (d.fs != 1000 or len(names) != 62 or len(set(names)) != 62 or "Cz" not in names or
            x.ndim != 2 or x.shape[1] != 62 or not np.isfinite(x).all() or
            starts.shape != (100,) or d.smt.shape != (4000, 100, 62) or
            not np.array_equal(d.time_interval, [0, 4000]) or not np.issubdtype(starts.dtype, np.integer) or
            Counter(labels.tolist()) != {1: 50, 2: 50} or
            not np.array_equal(d.y_class, np.where(labels == 1, "right", "left")) or
            not np.array_equal(d.y_logic, np.stack([labels == 1, labels == 2])) or
            np.any(np.diff(starts) < 6000) or starts[0] < 1000 or starts[-1] + 5000 > len(x)):
        raise ValueError(f"Invalid OpenBMI recording: {relative}")
    rows, epochs = [], []
    for index, (start, code) in enumerate(zip(starts, labels, strict=True)):
        w = np.ascontiguousarray(x[start-1000:start+5000].T)
        if not np.array_equal(w[:, 1000:5000].T, d.smt[:, index]):
            raise ValueError(f"OpenBMI provider epoch mismatch: {relative} #{index}")
        bad, peak = openbmi_screen(w, names)
        flags = dict(peak_to_peak_gt_1000_uv=peak > 1000)
        if bad:
            flags["channels"] = bad
        rows.append(event((sid, session, 0, index), sid, session, 0, code == 1, start,
                          relative, "guarded_window_integrity" if bad else None, flags))
        if not bad:
            epochs.append(preprocess(w, 1000, names.index("Cz")))
    return names, rows, np.stack(epochs)


def iv_record(path, relative, sid, session):
    rows, epochs = [], []
    for run, block in enumerate(loadmat(path, simplify_cells=True)["data"]):
        if not np.size(block["trial"]):
            continue
        if int(block["fs"]) != 250:
            raise ValueError(f"IV-2a sampling rate changed: {relative}")
        for i, (sample, code, bad) in enumerate(zip(block["trial"], block["y"], block["artifacts"], strict=True)):
            if code not in (1, 2):
                continue
            start = int(sample) - 1 + 500
            rows.append(event(("bnci2014_001", sid, session, str(run), int(sample)-1, i),
                              sid, session, str(run), code-1, start, relative,
                              "provider_artifact" if bad else None))
            if not bad:
                epochs.append(preprocess(block["X"][start-250:start+1250, :22].T, 250, 9))
    return IV_CHANNELS, rows, np.stack(epochs)


def read_edf(path, selected_names, rate):
    """Read source EDF/BDF samples and retain their digital clipping limits."""
    with path.open("rb") as handle:
        head = handle.read(256)
        count = int(head[252:256])
        records = int(head[236:244])
        duration = float(head[244:252])
        size = int(head[184:192])
        fields = []
        for width in (16,80,8,8,8,8,8,80,8,32):
            data = handle.read(width * count)
            fields.append([data[i:i+width].decode("latin1").strip() for i in range(0, len(data), width)])
        if handle.tell() != size or records <= 0 or duration <= 0:
            raise ValueError(f"Invalid EDF/BDF header: {path.name}")
        if head[192:197] in (b"EDF+D", b"BDF+D"):
            raise ValueError(f"Discontinuous EDF/BDF needs explicit segmentation: {path.name}")
        payload = handle.read()
    names, _, units, pmin, pmax, dmin, dmax, prefilter, spr, _ = fields
    samples = np.array(spr, dtype=int)
    offsets = np.r_[0, samples.cumsum()]
    bps = 3 if head[:1] == b"\xff" else 2
    if len(payload) != records * int(offsets[-1]) * bps:
        raise ValueError(f"Wrong EDF/BDF payload size: {path.name}")
    if bps == 2:
        digital = np.frombuffer(payload, dtype="<i2").reshape(records, -1)
    else:
        bytes3 = np.frombuffer(payload, dtype=np.uint8).reshape(records, -1, 3)
        digital = bytes3[:, :, 0].astype(np.int32) | (bytes3[:, :, 1].astype(np.int32) << 8)
        digital |= bytes3[:, :, 2].astype(np.int32) << 16
        digital = (digital ^ 0x800000) - 0x800000
    indices = [names.index(n) for n in selected_names]
    if any(names.count(names[i]) != 1 or samples[i]/duration != rate or units[i] != "uV" for i in indices):
        raise ValueError(f"Unexpected EDF/BDF channel properties: {path.name}")
    eeg = np.stack([digital[:, offsets[i]:offsets[i+1]].reshape(-1) for i in indices])
    low, high, a, b = (np.asarray([values[i] for i in indices], dtype=float)[:, None]
                       for values in (dmin, dmax, pmin, pmax))
    if np.any(high <= low) or np.any(b <= a):
        raise ValueError(f"Invalid digital or physical ranges: {path.name}")
    annotations = Counter()
    if "EDF Annotations" in names:
        i = names.index("EDF Annotations")
        for item in digital[:, offsets[i]:offsets[i+1]].astype("<i2").tobytes().split(b"\0"):
            parts = item.split(b"\x14")
            for code in (b"769", b"770"):
                if code in parts[1:]:
                    onset = float(parts[0].split(b"\x15")[0]) * rate
                    if abs(onset-round(onset)) > 1e-5:
                        raise ValueError(f"Invalid EDF annotation sample: {path.name}")
                    annotations[(round(onset), code)] += 1
    return eeg, low, high, a, (b-a)/(high-low), annotations, [prefilter[i] for i in indices]


def tsv(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def edf_record(dataset, path, relative, events, names, sid, session, run, rate):
    dig, low, high, lo, gain, annotations, prefilter = read_edf(path, names, rate)
    rows, epochs, cue_counts = [], [], Counter()
    selected = [(i,row) for i,row in enumerate(events) if row["trial_type"] in HANDS]
    for ordinal, (i,row) in enumerate(selected):
        sample = int(row["sample"])
        sample_time = float(row["onset"]) * rate
        onset = round(sample_time)
        if abs(sample_time-onset) > 1e-5 or onset != sample:
            raise ValueError(f"Event onset/sample mismatch: {relative}")
        if dataset == "weibo2014":
            onset += 3 * rate
        label = HANDS.index(row["trial_type"])
        if dataset == "dreyer2023c":
            cue_counts[(onset,(b"769",b"770")[label])] += 1
            uid = (sid, session, run, ordinal)
        else:
            uid = (dataset, sid, session, run, sample, i)
        if onset < rate or onset+5*rate > dig.shape[1]:
            raise ValueError(f"Real context unavailable: {relative}")
        raw = dig[:,onset-rate:onset+5*rate]
        bad = []
        if dataset == "zhou2016":
            for j, channel in enumerate(raw):
                values,lengths = plateau_values(channel)
                if np.any(((values==low[j,0]) | (values==high[j,0])) & (lengths>=math.ceil(.1*rate))):
                    bad.append(names[j])
        if dataset == "dreyer2023c":
            if np.any(np.ptp(raw.astype(np.int32),axis=1)==0):
                raise ValueError(f"Flat Dreyer channel: {relative}")
            for j,channel in enumerate(raw):
                values,lengths = plateau_values(channel)
                if lengths.max()>=rate or np.any(((values==low[j,0]) | (values==high[j,0])) & (lengths>=52)):
                    raise ValueError(f"Dreyer source integrity mismatch: {relative}")
        x = (raw.astype(float)-low)*gain+lo
        flags = dict(peak_to_peak_gt_1000_uv=bool(np.ptp(x,axis=1).max()>1000))
        if bad:
            flags["channels"] = bad
        rows.append(event(uid,sid,session,run,label,onset,relative,"digital_rail" if bad else None,flags))
        if not bad:
            epochs.append(preprocess(x,rate,names.index("Cz")))
    if dataset=="dreyer2023c" and (cue_counts!=annotations or Counter(r["label"] for r in rows)!={0:20,1:20}):
        raise ValueError(f"Dreyer EDF annotations differ from verified cue events: {relative}")
    return names,rows,np.stack(epochs)


def verify_release_file(root, entry):
    p = root / entry["path"]
    if not p.is_file() or p.stat().st_size != entry["size"]:
        raise ValueError(f"Missing or truncated source: {p}")
    if entry["checksum_algorithm"]=="sha256":
        digest=sha_file(p)
    elif entry["checksum_algorithm"]=="git":
        b=p.read_bytes()
        digest=hashlib.sha1(f"blob {len(b)}\0".encode()+b).hexdigest()
    else:
        raise ValueError(f"Unknown checksum algorithm: {p}")
    if digest!=entry["checksum"]:
        raise ValueError(f"Source checksum mismatch: {p}")
    return p


def jobs_for(raw, key, spec, dreyer_records):
    if key=="lee2019_mi":
        manifest=json.loads((raw/"verified_downloads.json").read_bytes())
        jobs=[]
        entries=sorted((x for x in manifest["files"] if x["dataset"]==key),
                       key=lambda x:(x["subject_id"],x["session_id"]))
        if [(e["subject_id"],e["session_id"]) for e in entries]!=[(s,t) for s in spec["subjects"] for t in (1,2)]:
            raise ValueError("OpenBMI source inventory changed")
        for e in entries:
            relative=e["relative_path"].replace("\\","/")
            entry=dict(path=relative,size=e["expected_bytes"],checksum_algorithm="sha256",checksum=e["expected_sha256"])
            jobs.append((entry,lambda e=e,r=relative:openbmi_record(raw/r,r,e["subject_id"],e["session_id"])))
        return raw,jobs
    if key=="bnci2014_001":
        root=raw/"compact_mi"
        manifest=json.loads((root/"raw_manifest.json").read_bytes())
        jobs=[]
        for e in sorted((x for x in manifest["files"] if x["dataset"]==key),key=lambda x:x["path"]):
            entry=dict(path=e["path"],size=e["bytes"],checksum_algorithm="sha256",checksum=e["sha256"])
            jobs.append((entry,lambda e=e:iv_record(root/e["path"],e["path"],e["subject"],e["part"])))
        if len(jobs)!=18:
            raise ValueError("IV-2a recording count mismatch")
        return root,jobs
    release,version,digest=spec["release"]
    root=raw/STUDY/release/version
    blob=(root/"manifest.json").read_bytes()
    if hashlib.sha256(blob).hexdigest()!=digest:
        raise ValueError(f"Manifest changed: {release}/{version}")
    index={e["path"]:e for e in json.loads(blob)}
    jobs=[]
    for sid in spec["subjects"]:
        sidecars=sorted(p for p in index if p.startswith(f"sub-{sid}/") and p.endswith("_events.tsv"))
        if len(sidecars)!=(1 if key=="weibo2014" else 6):
            raise ValueError(f"Unexpected session/run coverage for {key}/{sid}")
        for sidecar in sidecars:
            base=sidecar.removesuffix("_events.tsv")
            ses=sidecar.split("/")[1]
            run=base.rsplit("_run-",1)[1]
            if key=="dreyer2023c":
                record=dreyer_records[sid,int(run)]
                relative=record["file"]
                names=tuple(record["channel_order"])
                ses=int(ses.removeprefix("ses-"))
                run=int(run)
                if record["release_checksum"]!=index[relative]["checksum"]:
                    raise ValueError(f"Dreyer source object changed: {relative}")
            else:
                relative=base+("_eeg.bdf" if key=="weibo2014" else "_eeg.edf")
                channels=tsv(verify_release_file(root,index[base+"_channels.tsv"]))
                names=tuple(r["name"] for r in channels if r["type"]=="EEG")
            if len(names)!=spec["channels"] or len(set(names))!=len(names) or names.count("Cz")!=1:
                raise ValueError(f"Unexpected montage: {relative}")
            events=tsv(verify_release_file(root,index[sidecar]))
            jobs.append((index[relative],lambda p=relative,e=events,n=names,s=sid,t=ses,r=run:edf_record(
                key,root/p,p,e,n,s,t,r,spec["rate"])))
    return root,jobs


@dataclass(frozen=True)
class Prepared:
    X: np.ndarray
    rows: tuple
    channels: tuple
    manifest: dict

    @property
    def subjects(self):
        return np.array([row["subject"] for row in self.rows],dtype=int)

    def labels(self, indices):
        return np.array([self.rows[int(i)]["label"] for i in indices],dtype=np.int64)


def prepare(raw, output, key, config, dreyer_records=None, workers=3):
    spec=config["datasets"][key]
    if (output/"manifest.json").is_file():
        return load_prepared(output,key,config)
    output.mkdir(parents=True,exist_ok=True)
    lock=output/"PREPARING"
    with lock.open("x",encoding="utf-8") as out:
        out.write(str(os.getpid()))
    try:
        root,jobs=jobs_for(raw,key,spec,dreyer_records)
        if not jobs:
            raise ValueError(f"No source recordings: {key}")
        def run(job):
            entry,reader=job
            verify_release_file(root,entry)
            return reader()
        data=np.lib.format.open_memmap(output/"epochs.stage.npy",mode="w+",dtype=np.float64,
                                       shape=(spec["trials"],spec["channels"],512))
        rows,excluded,order,count=[],[],None,0
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for offset in range(0,len(jobs),workers):
                for names,records,epochs in pool.map(run,jobs[offset:offset+workers]):
                    if order is None:
                        order=names
                    if names!=order or count+len(epochs)>len(data):
                        raise ValueError(f"Unexpected channel order or trial count: {key}")
                    data[count:count+len(epochs)]=epochs
                    count+=len(epochs)
                    rows.extend(row for row in records if row["exclusion"] is None)
                    excluded.extend(row for row in records if row["exclusion"] is not None)
                if offset%(workers*5)==0:
                    print(key,"processed recordings",min(offset+workers,len(jobs)),"/",len(jobs),flush=True)
        data.flush()
        del data
        if count!=spec["trials"] or len(rows)!=count or len(excluded)!=spec["excluded"]:
            raise ValueError(f"Audit count mismatch for {key}: retained={count}, excluded={len(excluded)}")
        if key=="lee2019_mi":
            ex=sorted([*r["uid"][:2],r["uid"][3],r["native_onset"],HANDS[r["label"]].removesuffix("_hand")] for r in excluded)
            flags=sum(bool(r["flags"]["peak_to_peak_gt_1000_uv"]) for r in rows)
            if ex!=config["openbmi_excluded"] or flags!=723:
                raise ValueError("OpenBMI audited exclusions or quality flags changed")
        (output/"epochs.stage.npy").replace(output/"epochs.npy")
        write_json(output/"events.json",dict(eligible=rows,excluded=excluded))
        manifest=dict(dataset=key,channels=list(order),shape=[count,spec["channels"],512],
                      format=STUDY,spec_sha256=sha_json(spec),release=spec.get("release"),
                      input_objects=[e for e,_ in jobs],
                      files={n:sha_file(output/n) for n in ("epochs.npy","events.json")})
        write_json(output/"manifest.json",manifest)
        return load_prepared(output,key,config)
    finally:
        lock.unlink()


def load_prepared(path, key, config, pins=None):
    spec=config["datasets"][key]
    meta=json.loads((path/"manifest.json").read_bytes())
    if pins is not None and sha_file(path/"manifest.json")!=pins[key]:
        raise ValueError(f"Prepared dataset manifest pin mismatch: {key}")
    if (meta["dataset"]!=key or meta["format"]!=STUDY or meta["spec_sha256"]!=sha_json(spec)
            or set(meta["files"])!={"epochs.npy","events.json"}):
        raise ValueError(f"Unexpected prepared study input: {key}")
    for filename,digest in meta["files"].items():
        if sha_file(path/filename)!=digest:
            raise ValueError(f"Prepared data checksum mismatch: {key}/{filename}")
    events=json.loads((path/"events.json").read_bytes())
    rows=tuple(events["eligible"])
    X=np.load(path/"epochs.npy",allow_pickle=False,mmap_mode="r")
    channels=tuple(meta["channels"])
    if (X.shape!=(spec["trials"],spec["channels"],512) or X.dtype!=np.float64 or
            len(rows)!=len(X) or len(events["excluded"])!=spec["excluded"] or
            len(channels)!=len(set(channels)) or len(channels)!=spec["channels"] or channels.count("Cz")!=1 or
            len({tuple(r["uid"]) for r in rows+tuple(events["excluded"])})!=len(X)+spec["excluded"] or
            {r["subject"] for r in rows}!=set(spec["subjects"])):
        raise ValueError(f"Prepared shape, montage, or event mismatch: {key}")
    coverage={}
    for r in rows:
        coverage.setdefault((r["subject"],r["session"]),set()).add(r["label"])
    if any(c!={0,1} for c in coverage.values()):
        raise ValueError(f"Participant-session class coverage changed: {key}")
    return Prepared(X,rows,channels,meta)
