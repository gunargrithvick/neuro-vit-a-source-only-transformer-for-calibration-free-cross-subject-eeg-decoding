import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from zipfile import ZipFile

import pytest

from neurovit.reference_augmentation import Fold
from neurovit.reference_data import sha_file, sha_json, write_json
from neurovit.reference_study import ReferenceStudy


def test_automatic_backup_retries_before_training_and_keeps_verified_jobs(tmp_path, monkeypatch):
    script = Path(__file__).resolve().parents[1] / 'scripts/run_reference_study.py'
    monkeypatch.syspath_prepend(str(script.parent))
    spec = importlib.util.spec_from_file_location('run_reference_study', script)
    backup = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(backup)
    # This test isolates backup ordering; source-diagnostic recovery is covered
    # by the reporting/diagnostic tests.
    monkeypatch.setattr(backup, 'ensure_source_diagnostics', lambda study: [])
    monkeypatch.setattr(backup, 'diagnose_source_fit', lambda *args: None)

    study = object.__new__(ReferenceStudy)
    study.root = tmp_path / 'study' / 'same-run-id'
    study.identity = {'test': 'automatic backup'}
    study.config = {'conditions': ['real_car', 'car_mix', 'cz_mix']}
    fold = Fold('lee2019_mi', 1, 1, (1, 2), (3,), (4,), 0.025)
    study.folds = (fold,)
    study.jobs = tuple((fold, seed) for seed in (42, 43, 44))
    study.root.mkdir(parents=True)
    write_json(study.root / 'preflight.json', dict(identity=study.identity, passed=True, verified_folds=1))

    trained = []

    def fake_job(fold, seed):
        trained.append(seed)
        folder = study.folder(fold, seed)
        folder.mkdir(parents=True)
        report = {'fold': {'dataset': fold.dataset, 'key': fold.key}, 'seed': seed}
        write_json(folder / 'report.json', report)
        names = ['predictions.npz', *(f'{name}.pt' for name in study.conditions(fold))]
        for name in names:
            (folder / name).write_bytes(f'{seed} {name}'.encode())
        hashes = {name: sha_file(folder / name) for name in [*names, 'report.json']}
        write_json(folder / 'complete.json', dict(identity=sha_json(study.identity), hashes=hashes))
        return report

    study.run_job = fake_job
    backup.run_next_with_backup(study)
    snapshots = study.root.parent / 'backups' / study.root.name
    first = next(snapshots.glob('*.zip'))

    original_replace = Path.replace

    def fail_publish(path, destination):
        if path.suffix == '.zip':
            raise OSError('simulated interrupted backup')
        return original_replace(path, destination)

    with monkeypatch.context() as patch:
        patch.setattr(Path, 'replace', fail_publish)
        with pytest.raises(OSError, match='simulated interrupted backup'):
            backup.run_next_with_backup(study)
        assert trained == [42, 43]
        assert study.verified(fold, 43)['seed'] == 43
        assert list(snapshots.glob('*.zip')) == [first]
        with pytest.raises(OSError, match='simulated interrupted backup'):
            backup.run_next_with_backup(study)
        assert trained == [42, 43]

    backup.run_next_with_backup(study)
    assert trained == [42, 43, 44]
    latest, = snapshots.glob('*.zip')
    assert latest.name.endswith('-03-automatic.zip')
    restored = tmp_path / 'restored'
    with ZipFile(latest) as archive:
        assert archive.testzip() is None
        assert f'{study.root.name}/RUNNING' not in archive.namelist()
        archive.extractall(restored)
    study.root = restored / study.root.name
    assert json.loads((study.root / 'preflight.json').read_bytes())['identity'] == study.identity
    assert [study.verified(fold, seed)['seed'] for fold, seed in study.jobs] == trained


def test_same_count_backup_checks_contents_and_empty_run_cannot_hide_newer_zip(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'scripts'))
    from run_reference_study import backup_completed

    run = tmp_path / 'run-id'
    run.mkdir()
    done = {42}
    study = SimpleNamespace(root=run, jobs=[('fold', 42), ('fold', 43)],
                            verified=lambda f, s: {} if s in done else None)
    (run / 'seed_42').mkdir()
    (run / 'seed_42' / 'complete.json').write_bytes(b'42')
    archive_path = backup_completed(study)
    (run / 'seed_42').rename(tmp_path / 'old_42')
    done.clear()
    with pytest.raises(ValueError, match='newer automatic backup'):
        backup_completed(study)
    (run / 'seed_43').mkdir()
    (run / 'seed_43' / 'complete.json').write_bytes(b'43')
    done.add(43)
    assert backup_completed(study) == archive_path
    with ZipFile(archive_path) as archive:
        assert archive.namelist() == ['run-id/seed_43/complete.json']
        assert archive.read('run-id/seed_43/complete.json') == b'43'
    prior, = (archive_path.parent / 'history').rglob('*.zip')
    with ZipFile(prior) as archive:
        assert archive.read('run-id/seed_42/complete.json') == b'42'


def test_writer_lock_recovers_after_abrupt_process_exit(tmp_path, monkeypatch):
    project = Path(__file__).resolve().parents[1]
    monkeypatch.syspath_prepend(str(project / 'scripts'))
    from run_reference_study import writer_lock

    run = tmp_path / 'run-id'
    code = ('import os, sys; from pathlib import Path; from run_reference_study import writer_lock; '
            'guard=writer_lock(Path(sys.argv[1])); guard.__enter__(); os._exit(7)')
    env = os.environ | {'PYTHONPATH': os.pathsep.join(str(project / d) for d in ('src', 'scripts'))}
    result = subprocess.run([sys.executable, '-B', '-c', code, str(run)], env=env, timeout=90, check=False)
    assert result.returncode == 7
    assert (run / 'RUNNING').is_file()
    with writer_lock(run):
        with pytest.raises(RuntimeError, match='Another writer'):
            with writer_lock(run):
                pytest.fail('A second writer acquired the same lock')
    assert not (run / 'RUNNING').exists()
