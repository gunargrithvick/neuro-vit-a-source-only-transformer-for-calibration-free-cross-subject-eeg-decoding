"""Run local reference-mixing preflight, one explicitly authorized job, or reporting."""
from __future__ import annotations

import argparse
import json
import os
from contextlib import contextmanager
from copy import copy
from functools import lru_cache
from hashlib import file_digest
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from zipfile import BadZipFile, ZIP_DEFLATED, ZipFile
from zlib import error as ZipDataError

from neurovit.reference_augmentation import BAND
from neurovit.reference_data import STUDY,load_prepared,sha_file
from neurovit.reference_preflight import run_preflight
from neurovit.reference_study import ReferenceStudy,report_study
from reference_diagnostics import diagnose_source_fit
from reference_reporting import write_paper_tables

ROOT=Path(__file__).resolve().parents[1]


def open_study(config,pins,folders,output,device):
    frozen_band=[BAND.start/4,(BAND.stop-1)/4]  # 128 Hz / 512 samples
    if (config.get("split_seed")!=2042 or config.get("band_hz")!=frozen_band
            or config.get("decision_threshold")!=.5):
        raise ValueError(
            "Frozen reference study requires split_seed=2042, band_hz=[8, 30], and decision_threshold=0.5"
        )
    if set(pins)!=set(config["datasets"]) or set(folders)!=set(pins):
        raise ValueError("Exactly five prepared dataset folders and pins are required")
    @lru_cache(maxsize=5)
    def load_dataset(key):
        return load_prepared(Path(folders[key]),key,config,pins)
    return ReferenceStudy(config,pins,load_dataset,output,device)


@contextmanager
def os_writer_guard(path):
    """The OS releases this lock even if the parent process is killed."""
    with path.open("a+b") as handle:
        try:
            if os.name=="nt":
                import msvcrt
                handle.seek(0)
                msvcrt.locking(handle.fileno(),msvcrt.LK_NBLCK,1)
            else:
                import fcntl
                fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except OSError as exc:
            raise RuntimeError("Another writer holds this run's lock, or the lock is unavailable") from exc
        yield


def legacy_writer_exists(pid):
    if pid<=0:
        raise ValueError("Invalid legacy writer PID")
    if os.name=="nt":
        import ctypes
        from ctypes import wintypes
        kernel=ctypes.WinDLL("kernel32",use_last_error=True)
        kernel.OpenProcess.argtypes=(wintypes.DWORD,wintypes.BOOL,wintypes.DWORD)
        kernel.OpenProcess.restype=wintypes.HANDLE
        kernel.CloseHandle.argtypes=(wintypes.HANDLE,)
        handle=kernel.OpenProcess(0x1000,False,pid)  # Query limited information.
        if handle:
            kernel.CloseHandle(handle)
            return True
        return ctypes.get_last_error()!=87  # ERROR_INVALID_PARAMETER: PID is absent.
    try:
        os.kill(pid,0)
    except ProcessLookupError:
        return False
    except PermissionError:
        pass
    return True


@contextmanager
def writer_lock(run):
    run.mkdir(parents=True,exist_ok=True)
    guards=run.parent/"locks"
    guards.mkdir(exist_ok=True)
    lock=run/"RUNNING"
    with os_writer_guard(guards/f"{run.name}.lock"):
        if lock.exists():
            marker=lock.read_text(encoding="utf-8").strip()
            # The guard proves any earlier guarded writer is gone. Older
            # versions used PID-only markers and require a separate check.
            if not marker.startswith("os-guarded:") and (not marker.isdecimal() or legacy_writer_exists(int(marker))):
                raise RuntimeError("An active or unverified legacy RUNNING marker is present")
            lock.unlink()
            print("Recovered interrupted writer lock:",run,flush=True)
        owner=guards/f"{run.name}.owner"
        owner.write_text(f"os-guarded:{os.getpid()}",encoding="utf-8")
        # Publish a complete marker without overwriting a legacy writer's lock.
        os.link(owner,lock)
        try:
            yield
        finally:
            lock.unlink()


def require_preflight(study, live_root):
    path=live_root/"preflight.json"
    if not path.is_file():
        raise RuntimeError("Complete the verified preflight in this environment before training")
    proof=json.loads(path.read_bytes())
    if (proof.get("identity")!=study.identity or not proof.get("passed")
            or proof.get("verified_folds")!=len(study.folds)):
        raise RuntimeError("Stale, incomplete, or incompatible preflight")


def run_guarded_preflight(study):
    with writer_lock(study.root):
        return run_preflight(study)


def write_guarded_report(study):
    with writer_lock(study.root):
        completed, diagnosed = completed_job_status(study)
        if len(completed) != len(diagnosed):
            raise RuntimeError(
                'A verified job is missing its source-only fitting diagnostic. '
                'Run Cell 7 once to regenerate it before reporting.'
            )
        return write_paper_tables(study,report_study(study))


def archive_matches(path, hashes):
    try:
        with ZipFile(path) as archive:
            names=archive.namelist()
            if len(names)!=len(hashes) or set(names)!=set(hashes):
                return False
            for name,expected in hashes.items():
                with archive.open(name) as file:
                    if file_digest(file,"sha256").hexdigest()!=expected:
                        return False
        return True
    except (BadZipFile,EOFError,ZipDataError):
        return False


def automatic_backup_path(run,count):
    return run.parent/"backups"/run.name/f"neurovit-backup-{run.name}-{count:02d}-automatic.zip"


def keep_divergent_backup(destination,hashes):
    if not destination.is_file():
        return
    try:
        with ZipFile(destination) as archive:
            divergent=False
            for name in archive.namelist():
                if name.endswith("/complete.json"):
                    with archive.open(name) as member:
                        if file_digest(member,"sha256").hexdigest()!=hashes.get(name):
                            divergent=True
                            break
    except (BadZipFile,EOFError,ZipDataError):
        return
    if divergent:
        prior=destination.parent/"history"/sha_file(destination)[:16]/destination.name
        prior.parent.mkdir(parents=True,exist_ok=True)
        if not prior.exists():
            os.link(destination,prior)
        print("Preserved divergent same-count backup:",prior,flush=True)


def backup_under_lock(study):
    """Archive verified results while the caller holds the shared writer lock."""
    run=study.root
    count=sum(study.verified(fold,seed) is not None for fold,seed in study.jobs)
    destination=automatic_backup_path(run,count)
    backups=destination.parent
    prefix=f"neurovit-backup-{run.name}-"
    previous=list(backups.glob(f"{prefix}[0-9][0-9]-automatic.zip"))
    if any(path.name>destination.name for path in previous):
        raise ValueError("A newer automatic backup exists. Restore it before continuing.")
    if not count:
        return None
    files={p.relative_to(run.parent).as_posix():p for p in sorted(run.rglob("*"))
           if p.is_file() and p!=run/"RUNNING"}
    hashes={name:sha_file(path) for name,path in files.items()}
    if destination.is_file() and archive_matches(destination,hashes):
        return destination

    backups.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=backups) as temporary:
        staged=Path(temporary)/destination.name
        with ZipFile(staged,"w",compression=ZIP_DEFLATED,compresslevel=1) as archive:
            for name,path in files.items():
                archive.write(path,name)
        if not archive_matches(staged,hashes):
            raise OSError("Automatic backup differs from the live run")
        keep_divergent_backup(destination,hashes)
        staged.replace(destination)

    for path in previous:
        if path!=destination:
            path.unlink()
    return destination


def backup_completed(study):
    if not study.root.is_dir():
        return None
    with writer_lock(study.root):
        return backup_under_lock(study)


def show_backup(backup):
    if backup is not None:
        print("Automatic backup:",backup,flush=True)
        print("Backup SHA-256:",sha_file(backup),flush=True)


def checked_diagnostics(study,fold,seed,report):
    folder=study.folder(fold,seed)
    path=folder/"source_diagnostics.json"
    if not path.is_file():
        return None
    diag=json.loads(path.read_bytes())
    if (diag["seed"]!=seed or diag["fold"]!=report["fold"]
            or diag["report_sha256"]!=sha_file(folder/"report.json")
            or set(diag["conditions"])!=set(study.conditions(fold))
            or any(d["checkpoint_sha256"]!=report["training"][condition]["checkpoint_sha256"]
                   for condition,d in diag["conditions"].items())):
        raise ValueError(f"Source fitting diagnostics do not match the verified job: {path}")
    return path


def completed_job_status(study):
    completed,diagnosed=[],[]
    for fold,seed in study.jobs:
        report=study.verified(fold,seed)
        if report is not None:
            completed.append((fold.dataset,fold.key,seed))
            diag=checked_diagnostics(study,fold,seed,report)
            if diag is not None:
                diagnosed.append(diag)
    return completed,diagnosed


def ensure_source_diagnostics(study):
    """Regenerate only missing post-fit source diagnostics before scheduling.

    A diagnostic never changes a checkpoint, prediction, score, or job
    completion marker. Existing diagnostics must validate exactly; a corrupt or
    foreign diagnostic raises instead of being silently replaced.
    """
    repaired=[]
    for fold,seed in study.jobs:
        report=study.verified(fold,seed)
        if report is None:
            continue
        path=checked_diagnostics(study,fold,seed,report)
        if path is None:
            diagnose_source_fit(study,fold,seed,report)
            path=checked_diagnostics(study,fold,seed,report)
            if path is None:
                raise RuntimeError(f'Failed to regenerate source diagnostics: {fold.dataset}/{fold.key}/{seed}')
            repaired.append(path)
    return repaired


def verify_backup_restore(study):
    """Test the real ZIP in a scratch directory without changing live artifacts."""
    with writer_lock(study.root):
        live={(f,s):r for f,s in study.jobs if (r:=study.verified(f,s)) is not None}
        if not live:
            raise RuntimeError("Run at least one scheduled job before testing backup restore")
        path=automatic_backup_path(study.root,len(live))
        with TemporaryDirectory(prefix=".restore-check-",dir=study.root.parent) as temp, ZipFile(path) as archive:
            names=archive.namelist()
            paths=[PurePosixPath(name) for name in names]
            if len(set(paths))!=len(names) or any(
                len(p.parts)<2 or p.parts[0]!=study.root.name or ".." in p.parts or "\\" in name
                for name,p in zip(names,paths,strict=True)
            ) or f"{study.root.name}/RUNNING" in names:
                raise ValueError("Unsafe or unexpected paths in automatic backup")
            archive.extractall(temp)
            restored=copy(study)
            restored.root=Path(temp)/study.root.name
            require_preflight(restored,restored.root)
            found={(f,s):r for f,s in study.jobs if (r:=restored.verified(f,s)) is not None}
            if set(found)!=set(live):
                raise ValueError("Backup contains a different set of completed jobs")
            for (fold,seed),report in found.items():
                original=study.folder(fold,seed)
                recovered=restored.folder(fold,seed)
                if sha_file(original/"complete.json")!=sha_file(recovered/"complete.json"):
                    raise ValueError("Restored job hashes differ from the live run")
                diag=checked_diagnostics(restored,fold,seed,report)
                live_diag=checked_diagnostics(study,fold,seed,live[fold,seed])
                if (diag is None)!=(live_diag is None) or (diag is not None and sha_file(diag)!=sha_file(live_diag)):
                    raise ValueError("Restored source diagnostics differ from the live run")
        return dict(verified_jobs=len(live),backup=str(path),sha256=sha_file(path))


def run_next_with_backup(study):
    # Retry an interrupted snapshot before starting the next paired job.
    require_preflight(study,study.root)
    with writer_lock(study.root):
        repaired=ensure_source_diagnostics(study)
        if repaired:
            print('Recovered source-only diagnostics:',len(repaired),flush=True)
        backup=backup_under_lock(study)
        pending=next(((f,s) for f,s in study.jobs if study.verified(f,s) is None),None)
        if pending is None:
            print("All paired jobs complete",flush=True)
            show_backup(backup)
            return None
        result=study.run_job(*pending)
        print(f'Completed {result["fold"]["dataset"]}/{result["fold"]["key"]} seed {result["seed"]}',flush=True)
        try:
            diagnose_source_fit(study,*pending,result)
        finally:
            show_backup(backup_under_lock(study))
        return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("preflight","run-next","report","verify-backup"))
    parser.add_argument("--device",default="cpu")
    parser.add_argument("--execute-frozen",action="store_true")
    parser.add_argument("--use-both-t4s",action="store_true",help="Run up to two independent paired jobs")
    args=parser.parse_args()
    if args.action=="run-next" and not args.execute_frozen:
        parser.error("Training a paired job requires --execute-frozen")
    config=json.loads((ROOT/"configs/reference_amplitude_mixing.json").read_bytes())
    folders={k:ROOT/"data/processed"/STUDY/k for k in config["datasets"]}
    pins=json.loads((ROOT/"configs/reference_data_pins.json").read_bytes())
    for k,p in folders.items():
        if sha_file(p/"manifest.json")!=pins[k]:
            raise ValueError(f"Local dataset manifest mismatch: {k}")
    study=open_study(config,pins,folders,ROOT/"results"/STUDY,args.device)
    if args.action=="preflight":
        proof=run_guarded_preflight(study)
        print("Preflight passed:",proof["verified_folds"],"folds; planned fits:",proof["planned_fits"])
        if args.use_both_t4s:
            from reference_parallel import run_dual_t4_parity
            run_dual_t4_parity(study,folders)
    elif args.action=="run-next":
        if args.use_both_t4s:
            from reference_parallel import run_next_batch
            run_next_batch(study,folders,use_both=True)
        else:
            run_next_with_backup(study)
    elif args.action=="report":
        print("Complete cohort report:",write_guarded_report(study)["complete"])
    else:
        print(json.dumps(verify_backup_restore(study),indent=2))
    print(study.root)


if __name__=="__main__":
    main()
