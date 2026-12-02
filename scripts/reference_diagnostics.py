"""Observe frozen checkpoints on source EEG and exercise the same fit on a synthetic fixture."""

import numpy as np
import torch

from neurovit.model import NeuroViT, NeuroViTConfig
from neurovit.reference_augmentation import Fold, audit_hash
from neurovit.reference_data import car, sha_file, write_json
from neurovit.reference_study import (
    array_digest, fit_source, metrics, normalize, normalizer, parts, state_digest,
)
from neurovit.training import _loader, _predict


def source_train_panel(rows, train, fold):
    """Use a fixed panel of up to 12 real trials per training participant and class."""
    groups = {}
    for i in train:
        row = rows[i]
        groups.setdefault((row['subject'], row['label']), []).append(i)
    return np.array(sorted(i for group in groups.values() for i in sorted(
        group, key=lambda j: audit_hash('fitting_diagnostics', fold.dataset, fold.key, rows[j]['uid'])
    )[:12]), dtype=np.int64)


def split_diagnostics(labels, subjects, probs, decision_threshold=.5):
    # Match the frozen inference convention: exact 0.5 ties map to class 0.
    predictions = probs[:, 1] > decision_threshold

    def scores(indices):
        y, p = labels[indices], predictions[indices]
        actual = probs[indices, y].astype(np.float64)
        return dict(**metrics(y, p), trials=len(y),
                    predicted_counts=np.bincount(p, minlength=2).tolist(),
                    cross_entropy=float(-np.log(np.maximum(actual, np.finfo(np.float32).tiny)).mean()))

    participants = {str(int(s)): scores(np.flatnonzero(subjects == s)) for s in np.unique(subjects)}
    macro = {key: float(np.mean([row[key] for row in participants.values()]))
             for key in ('balanced_accuracy', 'worst_class_recall', 'recall_left', 'recall_right')}
    return dict(overall=scores(np.arange(len(labels))), participant_macro=macro, participants=participants)


def diagnose_source_fit(study, fold, seed, report):
    """Generate observational metrics without target inference, adaptation, or model selection."""
    data = study.load_dataset(fold.dataset)
    train, validation, _ = parts(data, fold, study.config)
    mean, scale = normalizer(data.X[train])
    norm_hash = array_digest(mean, scale)
    panel = source_train_panel(data.rows, train, fold)
    splits = {'source_train_panel': panel, 'source_validation': validation}
    inputs = {}
    for name, rows in splits.items():
        inputs[name] = (_loader(normalize(data.X[rows], mean, scale), None,
                                study.config['batch_size'], False, seed), data.labels(rows), data.subjects[rows])
    folder = study.folder(fold, seed)
    model = NeuroViT(NeuroViTConfig()).to(study.device)
    conditions = {}
    for condition in study.conditions(fold):
        record = report['training'][condition]
        state = torch.load(folder / f'{condition}.pt', map_location='cpu', weights_only=True)
        if record['normalizer_sha256'] != norm_hash or record['checkpoint_sha256'] != state_digest(state):
            raise ValueError('Source diagnostics disagree with the verified training artifacts')
        model.load_state_dict(state)
        scores = {}
        for name, (loader, y, subjects) in inputs.items():
            _, probs = _predict(model, loader, study.device)
            scores[name] = split_diagnostics(y, subjects, probs, study.config['decision_threshold'])
        conditions[condition] = dict(checkpoint_sha256=record['checkpoint_sha256'],
                                     selected_epoch=record['selected_epoch'],
                                     learning_history=record['history'], **scores)
    path = folder / 'source_diagnostics.json'
    write_json(path, dict(fold=report['fold'], seed=seed, report_sha256=sha_file(folder / 'report.json'),
                         source_train_trial_uids=[data.rows[i]['uid'] for i in panel],
                         source_validation_trials=len(validation), conditions=conditions))
    print('Source-only fitting diagnostics:', path, flush=True)


def parity_fixture(config, device):
    """Train one full synthetic batch and compare the checkpoint and validation predictions."""
    rng = np.random.default_rng(2042)
    batch = config['batch_size']
    labels = np.tile([0, 1], batch // 2)
    x = car(rng.normal(size=(batch, 62, 512)))
    vx = car(rng.normal(size=(8, 62, 512)))
    rows = tuple(dict(uid=[int(i)], subject=1 if i < batch // 2 else 2, label=int(label))
                 for i, label in enumerate(labels))
    fold = Fold('synthetic_t4_parity', 1, 1, (1, 2), (3,), (), .025)
    mean, scale = normalizer(x)
    vx = normalize(vx, mean, scale)
    seed = config['seeds'][0]
    state, record = fit_source(x, rows, vx, np.tile([0, 1], 4), np.full(8, 3), 1, fold, seed,
                               fold.audited_strength, mean, scale, 'cz_mix', config, device, epochs=1)
    model = NeuroViT(NeuroViTConfig(**config['model'])).to(device)
    model.load_state_dict(state)
    _, probs = _predict(model, _loader(vx, None, batch, False, seed), device)
    return {key: record[key] for key in ('initial_sha256', 'normalizer_sha256', 'schedule_sha256',
                                         'checkpoint_sha256')} | {'prediction_sha256': array_digest(probs)}
