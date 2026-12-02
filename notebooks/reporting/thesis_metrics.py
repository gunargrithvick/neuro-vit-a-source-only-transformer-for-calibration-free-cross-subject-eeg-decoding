# CELL 10 - THESIS METRICS FROM THE COMPLETED STUDY (NO TRAINING)
# Run after Cell 1 only (or Cells 1-3 if already initialized). No GPU needed. Uses the complete verified study.
# Participant/seed metrics are derived from frozen probabilities; the decision threshold is unchanged.
import collections, csv, hashlib, io, json, zipfile
from pathlib import Path
import numpy as np
from sklearn.metrics import accuracy_score, balanced_accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from neurovit.reference_augmentation import folds
from neurovit.reference_data import sha_file, STUDY
if 'CODE_ROOT' in globals():
    CONFIG = json.loads((CODE_ROOT/'configs/reference_amplitude_mixing.json').read_bytes())
    INPUT_PINS = json.loads((CODE_ROOT/'configs/reference_data_pins.json').read_bytes())
    RESULT_ROOT = Path('/kaggle/working') / STUDY
FINAL_RUN_ID = '25087ea076cfe4776d2e518aaec886f8b0fe8513c49f1873ed224f0f8e796d02'
FINAL_BACKUP_SHA = '0a135f0efd46aa37e5507c639c3511d245bba8da031ea205bbb23d87321d58aa'
FINAL_METADATA_SHA = 'ea41b00d5facb5825bfc27b2dae3c27c7ba3f9415fe9a76055f88750d40cb978'
FINAL_ROOT = RESULT_ROOT / FINAL_RUN_ID[:16]
REPORT_OUTPUT = RESULT_ROOT.parent / 'neurovit_thesis_reporting' / FINAL_RUN_ID[:16]
BACKUP_NAME = 'neurovit-backup-25087ea076cfe477-96-automatic.zip'
# Read the private reporting input even if Kaggle unpacked the archive. Never copy training data or refit.
backup_override = globals().get('REPORT_ARCHIVE_OVERRIDE', None)
folder_override = globals().get('REPORT_FOLDER_OVERRIDE', None)
if folder_override:
    FINAL_ROOT = Path(folder_override)
elif not backup_override and not (FINAL_ROOT / 'paper_results.json').is_file():
    attached = [p.parent for p in Path('/kaggle/input').rglob('paper_results.json')
                if p.parent.name == FINAL_RUN_ID[:16]]
    if len(attached) > 1:
        raise RuntimeError('Multiple attached copies of the completed study; choose REPORT_FOLDER_OVERRIDE')
    if attached:
        FINAL_ROOT = attached[0]
candidates = [Path(backup_override)] if backup_override else [
    RESULT_ROOT / 'backups' / FINAL_RUN_ID[:16] / BACKUP_NAME,
    *Path('/kaggle/input').rglob(BACKUP_NAME)]
if backup_override or not (FINAL_ROOT / 'paper_results.json').is_file():
    candidates = list(dict.fromkeys(p for p in candidates if p.is_file()))
    if len(candidates) != 1:
        raise RuntimeError('Complete study unavailable or ambiguous. Restore/attach its verified 96-job backup; do not retrain.')
    if sha_file(candidates[0]) != FINAL_BACKUP_SHA:
        raise ValueError('Complete backup checksum mismatch')
    report_zip = zipfile.ZipFile(candidates[0])
else:
    report_zip = None
def report_read(name):
    return report_zip.read(FINAL_RUN_ID[:16] + '/' + name) if report_zip else (FINAL_ROOT / name).read_bytes()
def report_json(name):
    return json.loads(report_read(name))
def require(condition, message):
    if not condition:
        raise ValueError(message)
def digest(raw):
    return hashlib.sha256(raw).hexdigest()
report_rows, plot_trials, source_traces, selected_losses = [], collections.defaultdict(list), collections.defaultdict(list), collections.defaultdict(list)
report_names = {'lee2019_mi':'OpenBMI','bnci2014_001':'IV-2a','weibo2014':'Weibo2014','dreyer2023c':'Dreyer2023C','zhou2016':'Zhou2016'}
report_arms = {'real_car':'Real CAR','car_mix':'CAR mixing','cz_mix':'Cz mixing','car_matched':'CAR matched','cz_matched':'Cz matched'}
try:
    # Verify the original aggregate metadata even for Kaggle's unpacked dataset.
    metadata_files = ['paper_results.json','study_report.json']
    for fold in folds(CONFIG):
        for seed in CONFIG['seeds']:
            prefix = f'{fold.dataset}/fold_{fold.key:02d}/seed_{seed}/'
            metadata_files.extend([prefix+'complete.json',prefix+'source_diagnostics.json'])
    metadata_payload = '\n'.join(name+':'+digest(report_read(name)) for name in sorted(metadata_files))
    require(digest(metadata_payload.encode()) == FINAL_METADATA_SHA, 'Completed study metadata differs from verified backup')
    paper_verified, study_verified = report_json('paper_results.json'), report_json('study_report.json')
    require(paper_verified['complete'] and study_verified['complete'], 'Study is incomplete')
    require(study_verified['identity']['inputs'] == INPUT_PINS, 'Study input pins differ')
    require(paper_verified['study_identity'] == study_verified['identity'], 'Report identity differs')
    event_data = {}
    for key, expected in INPUT_PINS.items():
        # Read only canonical metadata; no need to load the EEG arrays or initialize a GPU.
        known = globals().get('FOLDERS', {})
        locations = [known[key]] if key in known else [
            p.parent for p in Path('/kaggle/input').rglob(key+'/manifest.json') if sha_file(p)==expected]
        require(len(locations)<=1, 'Ambiguous input manifest: ' + key)
        if locations:
            manifest_raw = (locations[0]/'manifest.json').read_bytes()
            event_raw = (locations[0]/'events.json').read_bytes()
        else:
            data_archives = list(Path('/kaggle/input').rglob('neurovit_reference_mixing_data.zip'))
            require(len(data_archives)==1, 'Attach the frozen reference mixing EEG input')
            with zipfile.ZipFile(data_archives[0]) as data_zip:
                manifest_raw = data_zip.read(key+'/manifest.json')
                event_raw = data_zip.read(key+'/events.json')
        require(digest(manifest_raw) == expected, 'Input manifest mismatch: ' + key)
        require(digest(event_raw) == json.loads(manifest_raw)['files']['events.json'], 'Event checksum mismatch: ' + key)
        events = json.loads(event_raw)['eligible']
        event_data[key] = (np.array([r['subject'] for r in events]), np.array([r['label'] for r in events]))
    checked, jobs = 0, 0
    for fold in folds(CONFIG):
        key = fold.dataset
        subject, labels = event_data[key]
        arms = CONFIG['conditions'] + (CONFIG['matched_conditions'] if key == 'bnci2014_001' else [])
        expected_rows = np.flatnonzero(np.isin(subject, fold.test))
        for seed in CONFIG['seeds']:
            prefix = f'{key}/fold_{fold.key:02d}/seed_{seed}/'
            marker = report_json(prefix + 'complete.json')
            require(marker['identity'] == FINAL_RUN_ID, 'Foreign completed job: ' + prefix)
            require(set(marker['hashes']) == {'report.json','predictions.npz'} | {a+'.pt' for a in arms}, 'Incomplete artifacts: ' + prefix)
            for name, sha in marker['hashes'].items():
                require(digest(report_read(prefix + name)) == sha, 'Artifact hash mismatch: ' + prefix + name)
                checked += 1
            result = report_json(prefix + 'report.json')
            diag = report_json(prefix + 'source_diagnostics.json')
            require(diag['report_sha256'] == marker['hashes']['report.json'], 'Diagnostic hash mismatch')
            require(result['seed'] == seed and all(set(result['fold'][g]) == set(getattr(fold,g)) for g in ('train','validation','test')), 'Partition or seed mismatch')
            with np.load(io.BytesIO(report_read(prefix + 'predictions.npz')), allow_pickle=False) as saved:
                require(set(saved.files) == {'target_rows', *arms} and np.array_equal(saved['target_rows'], expected_rows), 'Canonical held-out rows differ')
                y = labels[expected_rows]
                for arm in arms:
                    p = saved[arm]
                    require(p.shape == (len(y),2) and np.isfinite(p).all() and np.allclose(p.sum(1),1,atol=1e-5) and np.all((p>=0)&(p<=1)), 'Invalid probabilities')
                    pred = (p[:,1] > CONFIG['decision_threshold']).astype(int)
                    for person in fold.test:
                        mask = subject[expected_rows] == person
                        yt, yp, prob = y[mask], pred[mask], p[mask,1]
                        require(set(yt) == {0,1}, 'Missing class in participant')
                        a,b = recall_score(yt,yp,labels=[0,1],average=None,zero_division=0)
                        row = dict(dataset=key,condition=arm,participant=int(person),seed=int(seed),accuracy=accuracy_score(yt,yp),balanced_accuracy=balanced_accuracy_score(yt,yp),
                                   precision_macro=precision_score(yt,yp,average='macro',zero_division=0),recall_left=a,recall_right=b,
                                   f1_macro=f1_score(yt,yp,average='macro',zero_division=0),roc_auc=roc_auc_score(yt,prob),
                                   worst_class_recall=min(a,b),recall_gap=abs(a-b),one_class=int(len(np.unique(yp))==1))
                        require(abs(row['worst_class_recall']-result['participant_metrics'][str(person)][arm]['worst_class_recall'])<1e-10,'Recomputed WCR differs')
                        report_rows.append(row)
                    if seed == 42:
                        plot_trials[key,arm].append((y,pred,p[:,1]))
                    hist = result['training'][arm]['history']
                    require(len(hist) == CONFIG['epochs'] and {x['epoch'] for x in hist} == set(range(1,CONFIG['epochs']+1)), 'Incomplete learning history')
                    source_traces[key,arm].append([[x['source_loss'],x['source_validation_ba']] for x in hist])
                    g = diag['conditions'][arm]
                    selected_losses[key,arm].append([g['source_train_panel']['overall']['cross_entropy'],g['source_validation']['overall']['cross_entropy']])
            jobs += 1
finally:
    if report_zip: report_zip.close()
require(jobs==96 and checked==534 and len(report_rows)==801,'Incomplete verified study')
metric_names = ['accuracy','balanced_accuracy','precision_macro','recall_left','recall_right','f1_macro','roc_auc','worst_class_recall','recall_gap','one_class']
report_summary = []
for key in report_names:
    for arm in report_arms:
        rows = [r for r in report_rows if r['dataset']==key and r['condition']==arm]
        if rows:
            require(len(rows)==len(CONFIG['seeds'])*len(CONFIG['datasets'][key]['subjects']), 'Participant/seed coverage mismatch')
            summary = dict(dataset=key,condition=arm,**{m:float(np.mean([r[m] for r in rows])) for m in metric_names})
            require(abs(summary['worst_class_recall']-paper_verified['datasets'][key]['scopes']['all_eligible']['absolute'][arm]['worst_class_recall'])<1e-10,'Cohort WCR differs')
            report_summary.append(summary)
REPORT_OUTPUT.mkdir(parents=True,exist_ok=True)
for name,rows in [('participant_seed_metrics.csv',report_rows),('cohort_metrics.csv',report_summary)]:
    with (REPORT_OUTPUT/name).open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
try:
    import pandas as pd
    from IPython.display import display
except ImportError:
    for r in report_summary:
        print(r['dataset'],r['condition'],{m:round(100*r[m],2) for m in metric_names})
else:
    display(pd.DataFrame(report_summary).set_index(['dataset','condition']).mul(100).round(2))
print(f'Verified {jobs} jobs, {checked} completion-marker hashes and {len(report_rows)} participant/seed/condition evaluations.')
print('Metrics use equal participant/seed weighting. CSVs contain fractions; displayed values are percentages.')

