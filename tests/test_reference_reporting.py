import csv
import json
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np
import pytest

from neurovit.reference_augmentation import Fold
from neurovit.reference_data import sha_file, sha_json, write_json
from neurovit.reference_study import ReferenceStudy, score_predictions


def test_reference_scoring_uses_the_frozen_class_zero_tie_convention():
    labels = np.array([0, 1])
    rows = [dict(subject=1), dict(subject=1)]
    probabilities = {'real_car': np.full((2, 2), .5)}
    scored = score_predictions(labels, rows, probabilities, ['real_car'], 'synthetic')['1']['real_car']
    assert scored['recall_left'] == 1.0
    assert scored['recall_right'] == 0.0
    assert scored['worst_class_recall'] == 0.0


def test_reporting_reuses_verified_predictions_and_backup_restores_exact_jobs(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'scripts'))
    from run_reference_study import backup_completed, completed_job_status, verify_backup_restore, write_guarded_report

    study = object.__new__(ReferenceStudy)
    study.root = tmp_path / 'study' / 'test-run'
    study.root.mkdir(parents=True)
    study.identity = {'scope': 'synthetic only'}
    seeds = [42, 43, 44]
    conditions = ['real_car', 'car_mix', 'cz_mix']
    study.config = {'seeds': seeds, 'conditions': conditions, 'matched_conditions': [],
                    'decision_threshold': .5, 'bootstrap_seed': 1042,
                    'bootstrap_replicates': 24, 'openbmi_folds': [{'counts': [16, 8, 8]}],
                    'datasets': {'lee2019_mi': {'role': 'primary', 'subjects': [4]},
                                 'zhou2016': {'role': 'supplementary', 'subjects': [4]}}}
    primary = Fold('lee2019_mi', 1, 1, (1, 2), (3,), (4,), .025)
    incomplete = Fold('zhou2016', 1, 4, (1, 2), (3,), (4,), .025)
    study.folds = (primary, incomplete)
    study.jobs = tuple((fold, seed) for fold in study.folds for seed in seeds)
    rows = tuple(dict(subject=s, session=i // 4 + 1, label=i % 2,
                      flags={'peak_to_peak_gt_1000_uv': i == 1})
                 for s in range(1, 5) for i in range(8))
    labels = np.array([r['label'] for r in rows])
    data = SimpleNamespace(rows=rows, subjects=np.array([r['subject'] for r in rows]), labels=labels.__getitem__)

    def load_dataset(name):
        assert name == 'lee2019_mi', 'An incomplete cohort was opened for scoring'
        return data

    study.load_dataset = load_dataset
    write_json(study.root / 'preflight.json', dict(identity=study.identity, passed=True, verified_folds=2))
    targets = np.arange(24, 32)
    predicted = {'real_car': [0] * 8, 'car_mix': [0, 0, 0, 1, 0, 1, 0, 1],
                 'cz_mix': [0, 1, 0, 1, 0, 0, 0, 1]}
    probabilities = {c: np.eye(2)[p] for c, p in predicted.items()}
    exposures = {'attempted': 10, 'fallback': 2, 'effective': 8, 'delivered_sum': [.25, .50],
                 'delivered_max': [.05, .10]}
    metrics = score_predictions(labels[targets], rows[24:], probabilities, conditions, 'lee2019_mi')
    for seed in seeds:
        folder = study.folder(primary, seed)
        folder.mkdir(parents=True)
        predictions = folder / 'predictions.npz'
        np.savez_compressed(predictions, target_rows=targets, **probabilities)
        training = {c: {'checkpoint_sha256': c, 'augmentation': {} if c == 'real_car' else {'1:0': exposures}}
                    for c in conditions}
        report = dict(fold=asdict(primary), seed=seed, training=training, strength={'strength': .025},
                      participant_metrics=metrics, predictions_sha256=sha_file(predictions))
        write_json(folder / 'report.json', report)
        for c in conditions:
            (folder / f'{c}.pt').write_bytes(c.encode())
        names = ['predictions.npz', 'report.json', *(f'{c}.pt' for c in conditions)]
        write_json(folder / 'complete.json', dict(identity=sha_json(study.identity),
                                                  hashes={n: sha_file(folder / n) for n in names}))
        write_json(folder / 'source_diagnostics.json', dict(fold=report['fold'], seed=seed,
                   report_sha256=sha_file(folder / 'report.json'), conditions=training))

    completed, diagnosed = completed_job_status(study)
    assert len(completed) == len(diagnosed) == 3
    archive = backup_completed(study)
    receipt = verify_backup_restore(study)
    assert receipt == {'verified_jobs': 3, 'backup': str(archive), 'sha256': sha_file(archive)}

    report = write_guarded_report(study)
    assert not report['complete']
    assert 'scopes' not in report['datasets']['zhou2016']
    result = report['datasets']['lee2019_mi']
    scopes = result['scopes']
    effects = {k: v['paired']['cz_mix_minus_car_mix']['mean_pp'] for k, v in scopes.items()}
    assert effects == pytest.approx({'all_eligible': 0, 'session_1': 50, 'session_2': -50,
                                     'without_high_amplitude_flag': -100 / 3})
    assert scopes['all_eligible']['absolute']['real_car']['one_class_participant_seed_count'] == 3
    assert scopes['all_eligible']['absolute']['real_car']['one_class_participant_seed_rate'] == 1
    assert scopes['without_high_amplitude_flag']['trial_coverage']['retained_trials'] == 7
    assert result['augmentation']['by_condition']['car_mix']['fallback_rate'] == .2
    assert result['augmentation']['by_condition']['cz_mix']['mean_delivered_relative_rms'] == .05
    with (study.root / 'participant_seed_results.csv').open(newline='', encoding='utf-8') as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 36
    assert {r['dataset'] for r in rows} == {'lee2019_mi'}
    assert json.loads((study.root / 'paper_results.json').read_bytes())['analysis_plan_sha256']

    diagnostic = study.folder(primary, seeds[0]) / 'source_diagnostics.json'
    diagnostic_bytes = diagnostic.read_bytes()
    diagnostic.unlink()
    with pytest.raises(RuntimeError, match='missing its source-only fitting diagnostic'):
        write_guarded_report(study)
    diagnostic.write_bytes(diagnostic_bytes)

    with ZipFile(archive) as current:
        content = {n: current.read(n) for n in current.namelist() if '/seed_44/' not in n}
    with ZipFile(archive, 'w') as stale:
        for name, blob in content.items():
            stale.writestr(name, blob)
    with pytest.raises(ValueError, match='different set of completed jobs'):
        verify_backup_restore(study)


def test_matched_exposure_and_dreyer_phases_are_kept_separate(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'scripts'))
    from reference_reporting import dreyer_recording_phases, summarize_augmentation, summarize_scores

    conditions = ['real_car', 'car_mix', 'cz_mix', 'car_matched', 'cz_matched']
    y = np.array([0, 1, 0, 1])
    rows = [dict(subject=9, run=r) for r in (0, 1, 2, 3)]
    probs = {c: np.eye(2)[y] for c in conditions}
    probs['car_mix'] = np.eye(2)[[0, 0, 0, 1]]
    people = {'9': dict(fold=9, per_seed={'42': score_predictions(y, rows, probs, conditions, 'dreyer2023c')['9']})}
    phases = dreyer_recording_phases(people)
    assert summarize_scores(phases['acquisition'], [9], [42], conditions)['paired']['cz_mix_minus_car_mix']['mean_pp'] == 100
    assert summarize_scores(phases['feedback'], [9], [42], conditions)['paired']['cz_mix_minus_car_mix']['mean_pp'] == 0

    fold = Fold('bnci2014_001', 1, 9, (1, 2), (3,), (9,), .025)
    primary = dict(attempted=10, fallback=2, effective=8, delivered_sum=[.2, .4], delivered_max=[.05, .1])
    matched = dict(attempted=10, fallback=2, effective=8, delivered_sum=[.2, .2], delivered_max=[.05, .05])
    training = {c: {'augmentation': {'1:0': matched if c.endswith('_matched') else primary}}
                for c in conditions if c != 'real_car'}
    study = SimpleNamespace(jobs=[(fold, 42)], conditions=lambda _: conditions,
                            verified=lambda f, s: {'strength': {'strength': .025}, 'training': training})
    dose = summarize_augmentation(study, fold.dataset)['by_condition']
    assert dose['car_mix']['mean_delivered_relative_rms'] == .02
    assert dose['cz_mix']['mean_delivered_relative_rms'] == .04
    assert dose['car_matched'] == dose['cz_matched']
