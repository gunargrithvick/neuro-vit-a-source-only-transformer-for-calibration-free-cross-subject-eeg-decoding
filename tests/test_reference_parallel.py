import json
from pathlib import Path
import subprocess
import sys
from zipfile import ZipFile

import pytest

from neurovit.reference_augmentation import Fold
from neurovit.reference_data import write_json
from neurovit.reference_study import ReferenceStudy


FAKE_WORKER = '''
import json
import os
from pathlib import Path
import sys
import time
from neurovit.reference_data import sha_file, sha_json, write_json

req = json.loads(Path(sys.argv[1]).read_bytes())
stage = Path(req['staging'])
slot = req['slot']
assert os.environ['CUDA_VISIBLE_DEVICES'] == ('2', '5')[slot]
(stage.parent / f'ready-{slot}').touch()
deadline = time.monotonic() + 10
while not all((stage.parent / f'ready-{i}').exists() for i in (0, 1)):
    if time.monotonic() > deadline:
        raise RuntimeError('Workers did not overlap')
    time.sleep(0.01)
if req.get('mode') == 'parity':
    prediction = 'different' if slot == 1 and os.environ.get('FAIL_TEST_PARITY') == 'yes' else 'same'
    write_json(stage / 'parity.json', {'gpu_uuid': f'test-{slot}', 'hashes': {'prediction': prediction}})
    sys.exit(0)
dataset, fold, seed = req['job']
if seed == 43 and os.environ.get('FAIL_TEST_WORKER') == 'yes':
    sys.exit(7)
folder = stage / Path(req['live_root']).name / dataset / f'fold_{fold:02d}' / f'seed_{seed}'
folder.mkdir(parents=True)
names = ['predictions.npz', *(f'{c}.pt' for c in req['config']['conditions'])]
for name in names:
    (folder / name).write_bytes(f'{seed}:{name}'.encode())
write_json(folder / 'report.json', {'fold': {'dataset': dataset, 'key': fold}, 'seed': seed})
hashes = {name: sha_file(folder / name) for name in [*names, 'report.json']}
write_json(folder / 'complete.json', {'identity': sha_json(req['identity']), 'hashes': hashes})
'''


def test_real_worker_entrypoint_exits_without_buffered_stdin_shutdown_abort(tmp_path):
    """The parent-death monitor may remain blocked when a worker finishes."""
    scripts = Path(__file__).resolve().parents[1] / 'scripts'
    request = tmp_path / 'invalid-request.json'
    request.write_text('{}', encoding='utf-8')
    process = subprocess.Popen(
        [sys.executable, '-B', str(scripts / 'reference_parallel.py'), str(request)],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
    )
    try:
        assert process.wait(timeout=30) == 1
        output = process.stdout.read().decode('utf-8', errors='replace')
    finally:
        process.stdin.close()
        process.stdout.close()
    assert 'Traceback' in output
    assert '_enter_buffered_busy' not in output
    assert 'Fatal Python error' not in output


def test_two_workers_overlap_and_failed_job_does_not_erase_other_completion(tmp_path, monkeypatch):
    scripts = Path(__file__).resolve().parents[1] / 'scripts'
    monkeypatch.syspath_prepend(str(scripts))
    import reference_parallel as parallel

    study = object.__new__(ReferenceStudy)
    study.root = tmp_path / 'study' / 'test-run'
    study.root.mkdir(parents=True)
    study.device = parallel.torch.device('cuda:0')
    study.identity = {'runtime': 'test-T4'}
    study.pins = {}
    study.config = {'conditions': ['real_car', 'car_mix', 'cz_mix']}
    fold = Fold('lee2019_mi', 1, 1, (1, 2), (3,), (4,), 0.025)
    study.folds = (fold,)
    study.jobs = tuple((fold, seed) for seed in (42, 43, 44))
    proof = study.root / 'preflight.json'

    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', '2,5')
    monkeypatch.setattr(parallel.torch.cuda, 'device_count', lambda: 2)
    monkeypatch.setattr(parallel.torch.cuda, 'get_device_name', lambda i: 'Tesla T4')
    monkeypatch.setattr(parallel, 'gpu_uuid', lambda i: f'test-{i}')
    monkeypatch.setattr(parallel, 'ensure_source_diagnostics', lambda study: [])
    monkeypatch.setattr(parallel, 'parity_identity', lambda study: {
        'runtime': study.identity, 'visible_devices': ['2', '5'], 'gpu_uuids': ['test-0', 'test-1']})
    with pytest.raises(RuntimeError, match='Complete the verified preflight'):
        parallel.run_next_batch(study, {}, use_both=True)
    write_json(proof, {'identity': study.identity, 'passed': True, 'verified_folds': 1})

    worker_script = tmp_path / 'fake_worker.py'
    worker_script.write_text(FAKE_WORKER, encoding='utf-8')
    original_popen = parallel.subprocess.Popen

    def synthetic_popen(args, **kwargs):
        return original_popen([sys.executable, '-B', str(worker_script), args[-1]], **kwargs)

    monkeypatch.setattr(parallel.subprocess, 'Popen', synthetic_popen)
    with pytest.raises(RuntimeError, match='parity check'):
        parallel.run_next_batch(study, {}, use_both=True)
    monkeypatch.setenv('FAIL_TEST_PARITY', 'yes')
    with pytest.raises(RuntimeError, match='synthetic parity failed'):
        parallel.run_dual_t4_parity(study, {})
    assert not parallel.dual_t4_parity_ready(study)
    monkeypatch.delenv('FAIL_TEST_PARITY')
    parallel.run_dual_t4_parity(study, {})
    assert parallel.dual_t4_parity_ready(study)
    monkeypatch.setenv('FAIL_TEST_WORKER', 'yes')
    with pytest.raises(RuntimeError, match='T4 1 exited with status 7'):
        parallel.run_next_batch(study, {}, use_both=True)
    assert study.verified(fold, 42)['seed'] == 42
    assert study.verified(fold, 43) is None
    assert not (study.root / 'RUNNING').exists()
    snapshots = study.root.parent / 'backups' / study.root.name
    first, = snapshots.glob('*.zip')
    assert first.name.endswith('-01-automatic.zip')

    monkeypatch.delenv('FAIL_TEST_WORKER')
    assert {r['seed'] for r in parallel.run_next_batch(study, {}, use_both=True)} == {43, 44}
    assert parallel.run_next_batch(study, {}, use_both=True) == []
    latest, = snapshots.glob('*.zip')
    assert latest.name.endswith('-03-automatic.zip')
    restored = tmp_path / 'restored'
    with ZipFile(latest) as archive:
        assert archive.testzip() is None
        assert f'{study.root.name}/RUNNING' not in archive.namelist()
        archive.extractall(restored)
    study.root = restored / study.root.name
    assert json.loads((study.root / 'preflight.json').read_bytes())['identity'] == study.identity
    assert [study.verified(fold, seed)['seed'] for _, seed in study.jobs] == [42, 43, 44]
