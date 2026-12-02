"""Paper tables and prespecified sensitivity checks from verified frozen predictions."""

import csv
from pathlib import Path

import numpy as np

from neurovit.reference_data import sha_file, write_json
from neurovit.reference_study import comparisons, parts, score_predictions


OPENBMI = 'lee2019_mi'
ALL_TRIALS = 'all_eligible'
METRICS = ('accuracy', 'balanced_accuracy', 'worst_class_recall', 'recall_left', 'recall_right', 'recall_gap')
PLAN = Path(__file__).resolve().parents[1] / 'docs/reference_analysis_plan.md'
CSV_FIELDS = ('dataset', 'scope', 'participant', 'fold', 'seed', 'condition', *METRICS, 'one_class_collapse')


def openbmi_sensitivity(study):
    """Reuse the original predictions. All three masks are fixed in the analysis plan."""
    data = study.load_dataset(OPENBMI)
    scopes = {name: {} for name in ('session_1', 'session_2', 'without_high_amplitude_flag')}
    coverage = {name: {'retained_trials': 0, 'omitted_trials': 0, 'by_class': [0, 0]} for name in scopes}
    for fold in (f for f in study.folds if f.dataset == OPENBMI):
        rows = parts(data, fold, study.config)[-1]
        meta = [data.rows[i] for i in rows]
        y = data.labels(rows)
        masks = {
            'session_1': np.array([r['session'] == 1 for r in meta]),
            'session_2': np.array([r['session'] == 2 for r in meta]),
            'without_high_amplitude_flag': np.array([not r['flags']['peak_to_peak_gt_1000_uv'] for r in meta]),
        }
        conditions = study.conditions(fold)
        for name, mask in masks.items():
            stats = coverage[name]
            stats['retained_trials'] += int(mask.sum())
            stats['omitted_trials'] += int((~mask).sum())
            for label in (0, 1):
                stats['by_class'][label] += int(((y == label) & mask).sum())
        for seed in study.config['seeds']:
            with np.load(study.folder(fold, seed) / 'predictions.npz', allow_pickle=False) as saved:
                if set(saved.files) != {'target_rows', *conditions} or not np.array_equal(saved['target_rows'], rows):
                    raise ValueError('OpenBMI sensitivity rows differ from the verified test partition')
                for name, mask in masks.items():
                    subset = [r for r, keep in zip(meta, mask, strict=True) if keep]
                    predictions = {c: saved[c][mask] for c in conditions}
                    scored = score_predictions(
                        y[mask],subset,predictions,conditions,OPENBMI,study.config['decision_threshold']
                    )
                    if set(map(int, scored)) != set(fold.test):
                        raise ValueError(f'OpenBMI sensitivity {name} is missing a test participant')
                    for participant, scores in scored.items():
                        record = scopes[name].setdefault(participant, {'fold': fold.key, 'per_seed': {}})
                        record['per_seed'][str(seed)] = scores
    return scopes, coverage


def summarize_scores(people, expected_people, seeds, conditions):
    if set(map(int, people)) != set(expected_people):
        raise ValueError('Reported participant identities differ from the frozen cohort')
    seed_keys = {str(s) for s in seeds}
    if any(set(row['per_seed']) != seed_keys for row in people.values()):
        raise ValueError('Reported participant seeds differ from the frozen design')
    absolute = {}
    for condition in conditions:
        rows = [[r['per_seed'][str(s)][condition] for s in seeds] for r in people.values()]
        collapsed = sum(a['one_class_collapse'] for group in rows for a in group)
        evaluations = len(people) * len(seeds)
        absolute[condition] = {
            **{key: float(np.mean([[a[key] for a in group] for group in rows])) for key in METRICS},
            'one_class_participant_seed_count': collapsed,
            'one_class_participant_seed_rate': collapsed / evaluations,
            'one_class_participants_any_seed': sum(any(a['one_class_collapse'] for a in group) for group in rows),
            'participant_seed_count': evaluations,
        }
    paired = {}
    for a, b in comparisons(conditions):
        deltas = np.array([[(r['per_seed'][str(s)][a]['worst_class_recall']
                             - r['per_seed'][str(s)][b]['worst_class_recall']) for s in seeds]
                           for r in people.values()])
        means = 100 * deltas.mean(axis=1)
        fold_keys = np.array([r['fold'] for r in people.values()])
        paired[f'{a}_minus_{b}'] = dict(
            mean_pp=float(means.mean()), median_pp=float(np.median(means)),
            range_pp=[float(means.min()), float(means.max())],
            favor_first=int((means > 0).sum()), ties=int((means == 0).sum()), favor_second=int((means < 0).sum()),
            participant_delta_pp=dict(zip(people, means.tolist(), strict=True)),
            fold_mean_pp={str(int(f)): float(means[fold_keys == f].mean()) for f in np.unique(fold_keys)},
            seed_mean_pp={str(s): float(value) for s, value in zip(seeds, 100 * deltas.mean(axis=0), strict=True)},
        )
    return dict(participants=len(people), absolute=absolute, paired=paired)


def summarize_augmentation(study, dataset):
    by_fold = {}
    totals = {}
    for fold, seed in study.jobs:
        if fold.dataset != dataset:
            continue
        job = study.verified(fold, seed)
        strength = job['strength']['strength']
        if strength != fold.audited_strength:
            raise ValueError('Reported augmentation strength differs from its frozen fold')
        row = by_fold.setdefault(str(fold.key), dict(strength=strength, seeds={}))
        measured = {}
        for condition in study.conditions(fold):
            if condition == 'real_car':
                continue
            arm = int(condition.startswith('cz_'))
            exposure = tuple(job['training'][condition]['augmentation'].values())
            record = dict(attempts=sum(e['attempted'] for e in exposure),
                          fallbacks=sum(e['fallback'] for e in exposure),
                          effective=sum(e['effective'] for e in exposure),
                          delivered_sum=float(sum(e['delivered_sum'][arm] for e in exposure)),
                          delivered_max=max((e['delivered_max'][arm] for e in exposure), default=0.0))
            measured[condition] = record
            acc = totals.setdefault(condition, dict(attempts=0, fallbacks=0, effective=0,
                                                    delivered_sum=0., delivered_max=0.))
            for key in ('attempts', 'fallbacks', 'effective', 'delivered_sum'):
                acc[key] += record[key]
            acc['delivered_max'] = max(acc['delivered_max'], record['delivered_max'])
        for car, cz in (('car_mix', 'cz_mix'), ('car_matched', 'cz_matched')):
            if car in measured and any(measured[car][k] != measured[cz][k] for k in ('attempts', 'fallbacks')):
                raise ValueError('Paired augmentation arms disagree on attempted and shared-fallback counts')
        row['seeds'][str(seed)] = measured

    def rates(r):
        n = r['attempts']
        return dict(**r, fallback_rate=r['fallbacks'] / n if n else None,
                    mean_delivered_relative_rms=r['delivered_sum'] / n if n else None)

    for fold in by_fold.values():
        for seed, records in fold['seeds'].items():
            fold['seeds'][seed] = {c: rates(r) for c, r in records.items()}
    return dict(by_condition={c: rates(r) for c, r in totals.items()}, by_fold=by_fold)


def append_rows(rows, dataset, scope, people):
    for participant, record in people.items():
        for seed, conditions in record['per_seed'].items():
            for condition, metrics in conditions.items():
                rows.append(dict(dataset=dataset, scope=scope, participant=participant, fold=record['fold'],
                                 seed=seed, condition=condition, **{key: metrics[key] for key in METRICS},
                                 one_class_collapse=metrics['one_class_collapse']))


def dreyer_recording_phases(people):
    scopes = {}
    for phase in ('acquisition', 'feedback'):
        scopes[phase] = {}
        for person, record in people.items():
            scores = {seed: {c: m['recording_phase'][phase] for c, m in conditions.items()}
                      for seed, conditions in record['per_seed'].items()}
            scopes[phase][person] = dict(fold=record['fold'], per_seed=scores)
    return scopes


def write_paper_tables(study, core_report):
    """Use the independently verified core report and withhold incomplete cohorts."""
    datasets, rows = {}, []
    for dataset, report in core_report['datasets'].items():
        entry = {k: report[k] for k in ('role', 'complete')}
        datasets[dataset] = entry
        if not report['complete']:
            entry['missing'] = report['missing']
            continue
        fold = next(f for f in study.folds if f.dataset == dataset)
        people = report['participant_results']
        scopes, coverage = {ALL_TRIALS: people}, {}
        if dataset == OPENBMI:
            sensitivity, coverage = openbmi_sensitivity(study)
            scopes.update(sensitivity)
        if dataset == 'dreyer2023c':
            scopes.update(dreyer_recording_phases(people))
        spec = study.config['datasets'][dataset]
        entry['scopes'] = {}
        for name, records in scopes.items():
            summary = summarize_scores(records, spec['subjects'], study.config['seeds'], study.conditions(fold))
            if name in coverage:
                summary['trial_coverage'] = coverage[name]
            append_rows(rows, dataset, name, records)
            entry['scopes'][name] = summary
        full = entry['scopes'][ALL_TRIALS]
        if any(not np.isclose(full['paired'][k]['mean_pp'], r['mean_pp'], rtol=0, atol=1e-12)
               for k, r in report['summary'].items()):
            raise ValueError('Paper-table effects differ from the primary scoring implementation')
        full['conditional_trial_bands_pp'] = {
            k: value['fixed_prediction_trial_band_pp'] for k, value in report['summary'].items()}
        entry['augmentation'] = summarize_augmentation(study, dataset)
    report = dict(complete=core_report['complete'], analysis_plan_sha256=sha_file(PLAN),
                  reporting_code_sha256=sha_file(Path(__file__)), study_identity=study.identity,
                  primary_dataset=OPENBMI, primary_scope=ALL_TRIALS, primary_contrast='cz_mix_minus_car_mix',
                  class_order=['left_hand', 'right_hand'], uncertainty=core_report['uncertainty'], datasets=datasets)
    path = study.root / 'participant_seed_results.csv'
    stage = path.with_suffix('.csv.tmp')
    with stage.open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    stage.replace(path)
    write_json(study.root / 'paper_results.json', report)
    return report
