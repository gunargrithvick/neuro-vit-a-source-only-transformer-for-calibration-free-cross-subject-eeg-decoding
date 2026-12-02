"""Run independent paired jobs in isolated, single-GPU worker processes."""

from copy import copy
from contextlib import ExitStack
from dataclasses import dataclass
import json
import os
from pathlib import Path
import subprocess
import sys
import traceback
from tempfile import TemporaryDirectory
from threading import Thread
from time import sleep
from typing import TextIO
from uuid import uuid4

from run_reference_study import (
    backup_under_lock, ensure_source_diagnostics, open_study, require_preflight,
    run_next_with_backup, show_backup, writer_lock,
)
from neurovit.reference_augmentation import Fold
from neurovit.reference_data import sha_file, write_json
from reference_diagnostics import diagnose_source_fit, parity_fixture
import torch


@dataclass
class Worker:
    slot: int
    fold: Fold
    seed: int
    root: Path
    process: subprocess.Popen
    log: TextIO


def t4_tokens(study):
    if str(study.device) != 'cuda:0' or torch.cuda.device_count() < 2 or any(
            'T4' not in torch.cuda.get_device_name(i) for i in (0, 1)):
        raise RuntimeError('Dual-GPU scheduling requires two Tesla T4s and the cuda:0 runtime identity')
    tokens = [token.strip() for token in os.environ.get('CUDA_VISIBLE_DEVICES', '0,1').split(',')[:2]]
    if len(set(tokens)) != 2 or not all(tokens):
        raise RuntimeError('Cannot isolate the two visible T4s')
    return tokens


def gpu_uuid(device):
    value = getattr(torch.cuda.get_device_properties(device), 'uuid', None)
    return str(value) if value is not None else None


def parity_identity(study):
    tokens = t4_tokens(study)
    try:
        drivers = subprocess.check_output(['nvidia-smi', '--query-gpu=driver_version', '--format=csv,noheader'],
                                          text=True, timeout=5).splitlines()
    except (OSError, subprocess.SubprocessError):
        drivers = []
    return dict(runtime=study.identity, visible_devices=tokens, gpu_uuids=[gpu_uuid(i) for i in (0, 1)],
                cudnn=torch.backends.cudnn.version(), driver_versions=sorted(set(drivers)),
                cublas_workspace=os.environ.get('CUBLAS_WORKSPACE_CONFIG'),
                launcher_sha256=sha_file(Path(__file__)),
                diagnostics_sha256=sha_file(Path(__file__).with_name('reference_diagnostics.py')))


def dual_t4_parity_ready(study):
    path = study.root / 'dual_t4_parity.json'
    if not path.is_file():
        return False
    proof = json.loads(path.read_bytes())
    return proof.get('passed') is True and proof.get('identity') == parity_identity(study)


def worker_environment(token):
    env = os.environ.copy()
    env['CUDA_VISIBLE_DEVICES'] = token
    env['PYTHONIOENCODING'] = 'utf-8'
    env['PYTHONPATH'] = os.pathsep.join([str(Path(__file__).resolve().parents[1] / 'src'),
                                       *([env['PYTHONPATH']] if env.get('PYTHONPATH') else [])])
    return env


def run_worker(request_path):
    req = json.loads(request_path.read_bytes())
    if torch.cuda.device_count() != 1:
        raise RuntimeError('A paired-job worker must see exactly one GPU')
    study = open_study(req['config'], req['pins'], req['folders'], Path(req['staging']), 'cuda:0')
    if study.identity != req['identity']:
        raise RuntimeError('The worker runtime differs from the verified T4 runtime')
    require_preflight(study, Path(req['live_root']))
    actual_uuid = gpu_uuid(0)
    if req.get('expected_uuid') is not None and actual_uuid != req['expected_uuid']:
        raise RuntimeError('The worker is attached to the wrong physical GPU')
    if req.get('mode') == 'parity':
        write_json(request_path.with_name('parity.json'),
                   dict(gpu_uuid=actual_uuid, hashes=parity_fixture(study.config, study.device)))
        return
    fold, seed = next((f, s) for f, s in study.jobs if (f.dataset, f.key, s) == tuple(req['job']))
    folder = study.folder(fold, seed)
    folder.mkdir(parents=True)
    write_json(folder / 'execution.json', dict(mode='independent_t4_worker', visible_slot=req['slot'],
                logical_device='cuda:0', gpu=torch.cuda.get_device_name(0), gpu_uuid=actual_uuid,
                launcher_sha256=sha_file(Path(__file__))))
    report = study.run_job(fold, seed)
    diagnose_source_fit(study, fold, seed, report)


def spawn_worker(stack, study, folders, staging, slot, token, **extra):
    staging.mkdir()
    request = staging / 'request.json'
    write_json(request, dict(config=study.config, pins=study.pins, identity=study.identity,
                folders={key: str(Path(path).resolve()) for key, path in folders.items()},
                staging=str(staging), live_root=str(study.root.resolve()), slot=slot, **extra))
    log_path = staging / 'worker.log'
    log_path.touch()
    log = stack.enter_context(log_path.open('r', encoding='utf-8', errors='replace'))
    with log_path.open('wb') as sink:
        process = subprocess.Popen([sys.executable, '-u', str(Path(__file__).resolve()), str(request)],
                                   env=worker_environment(token), stdin=subprocess.PIPE,
                                   stdout=sink, stderr=subprocess.STDOUT)
    return process, log


def stop_workers(processes):
    for process in processes:
        if process.poll() is None:
            process.terminate()
    for process in processes:
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
        finally:
            process.stdin.close()


def run_dual_t4_parity(study, folders):
    """Require identical synthetic fit and prediction hashes across isolated T4s."""
    identity = parity_identity(study)
    require_preflight(study, study.root)
    proof = study.root / 'dual_t4_parity.json'
    with writer_lock(study.root):
        write_json(proof, dict(passed=False, identity=identity))
        processes = []
        with TemporaryDirectory(prefix='.parity-', dir=study.root.parent) as temp, ExitStack() as stack:
            scratch = Path(temp)
            try:
                for slot, token in enumerate(identity['visible_devices']):
                    process, log = spawn_worker(stack, study, folders, scratch / str(slot), slot, token,
                                                mode='parity', expected_uuid=identity['gpu_uuids'][slot])
                    processes.append((process, log))
                for slot, (process, log) in enumerate(processes):
                    if process.wait(timeout=300):
                        raise RuntimeError(f'T4 {slot} parity worker failed:\n{log.read()}')
                results = [json.loads((scratch / str(slot) / 'parity.json').read_bytes()) for slot in (0, 1)]
            finally:
                stop_workers([process for process, _ in processes])
        first, second = results
        same_gpu = first['gpu_uuid'] is not None and first['gpu_uuid'] == second['gpu_uuid']
        passed = not same_gpu and first['hashes'] == second['hashes']
        write_json(proof, dict(passed=passed, identity=identity, workers=results))
        if not passed:
            raise RuntimeError('Dual-T4 synthetic parity failed. Check the parity report before using both GPUs.')
    print('DUAL T4 PARITY PASSED | synthetic source-only fit', flush=True)


def start_worker(stack, study, folders, scratch, slot, token, fold, seed):
    staging = scratch / str(slot)
    process, log = spawn_worker(stack, study, folders, staging, slot, token,
                               job=[fold.dataset, fold.key, seed], expected_uuid=gpu_uuid(slot))
    print(f'T4 {slot} started {fold.dataset}/{fold.key} seed {seed}', flush=True)
    return Worker(slot, fold, seed, staging / study.root.name, process, log)


def publish(study, worker):
    staged = copy(study)
    staged.root = worker.root
    result = staged.verified(worker.fold, worker.seed)
    if result is None:
        raise ValueError('Worker did not produce a complete paired job')
    destination = study.folder(worker.fold, worker.seed)
    destination.parent.mkdir(parents=True, exist_ok=True)
    previous = None
    if destination.exists():
        if study.verified(worker.fold, worker.seed) is not None:
            raise RuntimeError('Refusing to replace an already verified paired job')
        previous = destination.with_name(f'.{destination.name}-interrupted-{uuid4().hex}')
        destination.rename(previous)
    try:
        staged.folder(worker.fold, worker.seed).rename(destination)
    except OSError:
        if previous is not None:
            previous.rename(destination)
        raise
    print(f'Completed {worker.fold.dataset}/{worker.fold.key} seed {worker.seed}', flush=True)
    return result


def collect_workers(study, workers):
    active = list(workers)
    results, errors = [], []
    while active:
        for worker in active[:]:
            status = worker.process.poll()
            for line in worker.log.read().splitlines():
                print(f'T4 {worker.slot} | {line}', flush=True)
            if status is None:
                continue
            active.remove(worker)
            if status:
                errors.append(f'T4 {worker.slot} exited with status {status}')
                failure = study.root / 'worker_failures'
                failure.mkdir(exist_ok=True)
                worker.log.seek(0)
                (failure / f'{worker.fold.dataset}-{worker.fold.key}-{worker.seed}-{uuid4().hex}.log').write_text(
                    worker.log.read(), encoding='utf-8')
                # Preserve a fit that committed successfully before diagnostics failed.
                staged = copy(study)
                staged.root = worker.root
                if not (staged.folder(worker.fold, worker.seed) / 'complete.json').is_file():
                    continue
            try:
                results.append(publish(study, worker))
                show_backup(backup_under_lock(study))
            except (OSError, ValueError, RuntimeError, KeyError) as exc:
                errors.append(f'T4 {worker.slot}: {exc}')
        if active:
            sleep(0.5)
    return results, errors


def run_next_batch(study, folders, *, use_both):
    if not use_both or study.device.type != 'cuda' or torch.cuda.device_count() < 2:
        return run_next_with_backup(study)
    visible = t4_tokens(study)
    require_preflight(study, study.root)
    with writer_lock(study.root):
        repaired = ensure_source_diagnostics(study)
        if repaired:
            print('Recovered source-only diagnostics:', len(repaired), flush=True)
        if not dual_t4_parity_ready(study):
            raise RuntimeError('Run the dual-T4 parity check in Cell 5 before using both T4s')
        backup = backup_under_lock(study)
        jobs = [(f, s) for f, s in study.jobs if study.verified(f, s) is None][:2]
        if not jobs:
            print('All paired jobs complete', flush=True)
            show_backup(backup)
            return []
        workers, failures = [], []
        with TemporaryDirectory(prefix='.workers-', dir=study.root.parent) as temp, ExitStack() as stack:
            try:
                for slot, (fold, seed) in enumerate(jobs):
                    try:
                        workers.append(start_worker(stack, study, folders, Path(temp), slot, visible[slot], fold, seed))
                    except OSError as exc:
                        failures.append(f'T4 {slot}: {exc}')
                results, errors = collect_workers(study, workers)
                failures.extend(errors)
            finally:
                stop_workers([worker.process for worker in workers])
        if failures:
            raise RuntimeError('Paired-job batch incomplete or backup failed. ' + '; '.join(failures))
        return results


if __name__ == '__main__':
    def stop_if_parent_exits():
        if not sys.stdin.buffer.read(1):
            os._exit(75)

    Thread(target=stop_if_parent_exits, daemon=True).start()
    # This process deliberately keeps a daemon blocked on stdin so it is
    # terminated if its notebook parent disappears.  Bypass Python's normal
    # interpreter finalisation after the worker completes; otherwise CPython
    # can abort while finalising the still-blocked buffered reader.
    exit_code = 0
    try:
        run_worker(Path(sys.argv[1]))
    except BaseException:  # Preserve a useful worker log for the parent.
        traceback.print_exc()
        exit_code = 1
    try:
        sys.stdout.flush()
        sys.stderr.flush()
    finally:
        os._exit(exit_code)
