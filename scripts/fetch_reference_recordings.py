"""Fetch and verify the pinned public recordings used by the study."""
from __future__ import annotations

import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PureWindowsPath

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from neurovit.reference_data import STUDY,verify_release_file

ROOT=Path(__file__).resolve().parents[1]
RELEASE_DATASETS=("weibo2014","dreyer2023c","zhou2016")
INVENTORY_DATASETS=("lee2019_mi","bnci2014_001")


def session():
    client=requests.Session()
    client.mount("https://",HTTPAdapter(max_retries=Retry(total=5,backoff_factor=1,
                 status_forcelist=(429,500,502,503,504))))
    return client


def needed(key,path,ids):
    parts=path.split("/")
    source=parts[0]=="sourcedata"
    subject=parts[int(source)] if len(parts)>int(source) else ""
    if subject not in ids:
        return False
    if key=="dreyer2023c":
        return (source and path.endswith("_eeg.edf")) or (not source and path.endswith("_events.tsv"))
    return path.endswith(("_eeg.bdf","_eeg.edf","_channels.tsv","_events.tsv"))


def fetch(job):
    root,e=job
    path=root/e["path"]
    if path.is_file():
        verify_release_file(root,e)
        return
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+".partial")
    with session() as client,client.get(e["bytes_url"],stream=True,timeout=(20,90)) as reply,tmp.open("wb") as out:
        reply.raise_for_status()
        for chunk in reply.iter_content(2**20):
            out.write(chunk)
    verify_release_file(root,{**e,"path":str(tmp.relative_to(root))})
    tmp.replace(path)


def inventory_tasks(raw_root, inventory_root, key):
    """Translate the checked OpenBMI or IV-2a inventory to release jobs."""
    if key=="lee2019_mi":
        root,name=raw_root,"verified_downloads.json"
        keys=("relative_path","expected_bytes","expected_sha256","source_object_url")
    elif key=="bnci2014_001":
        root,name=raw_root/"compact_mi","raw_manifest.json"
        keys=("path","bytes","sha256","url")
    else:
        raise ValueError(f"No recording inventory for {key}")
    bundled=(inventory_root/name).read_bytes()
    jobs=[]
    for row in json.loads(bundled)["files"]:
        if row["dataset"]!=key:
            raise ValueError(f"Unexpected dataset in the bundled inventory: {name}")
        relative,size,digest,url=(row[field] for field in keys)
        path=Path(relative.replace("\\","/"))
        if path.is_absolute() or PureWindowsPath(relative).drive or ".." in path.parts:
            raise ValueError(f"Expected a relative recording path: {relative}")
        jobs.append((root,dict(path=path.as_posix(),size=size,
                               checksum_algorithm="sha256",checksum=digest,bytes_url=url)))
    if not jobs or len({job["path"] for _,job in jobs})!=len(jobs):
        raise ValueError(f"Missing or repeated recording paths: {name}")
    root.mkdir(parents=True,exist_ok=True)
    try:
        with (root/name).open("xb") as handle:
            handle.write(bundled)
    except FileExistsError:
        pass  # Preserve inventories in established project folders.
    return jobs


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--dataset",choices=(*RELEASE_DATASETS,*INVENTORY_DATASETS),action="append",
                     help="Repeat to select multiple datasets. The default fetches only Weibo, Dreyer, and Zhou.")
    cli.add_argument("--workers",default=6,type=int)
    args=cli.parse_args()
    cfg=json.loads((ROOT/"configs/reference_amplitude_mixing.json").read_bytes())
    tasks=[]
    with session() as client:
        for key in dict.fromkeys(args.dataset or RELEASE_DATASETS):
            if key in INVENTORY_DATASETS:
                tasks.extend(inventory_tasks(ROOT/"data/raw",ROOT/"docs/input_manifests",key))
                continue
            spec=cfg["datasets"][key]
            dataset,version,digest=spec["release"]
            root=ROOT/"data/raw"/STUDY/dataset/version
            path=root/"manifest.json"
            if path.is_file():
                raw=path.read_bytes()
            else:
                response=client.get(f"https://data.nemar.org/{dataset}/{version}/manifest.json",timeout=60)
                response.raise_for_status()
                raw=response.content
            if hashlib.sha256(raw).hexdigest()!=digest:
                raise ValueError(f"Pinned release manifest hash mismatch: {dataset}/{version}")
            if not path.is_file():
                path.parent.mkdir(parents=True,exist_ok=True)
                path.write_bytes(raw)
            ids={f"sub-{s}" for s in spec["subjects"]}
            tasks.extend((root,e) for e in json.loads(raw) if needed(key,e["path"],ids))
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for i,_ in enumerate(pool.map(fetch,tasks),1):
            if i%15==0 or i==len(tasks):
                print(f"Verified {i}/{len(tasks)} source files",flush=True)


if __name__=="__main__":
    main()
