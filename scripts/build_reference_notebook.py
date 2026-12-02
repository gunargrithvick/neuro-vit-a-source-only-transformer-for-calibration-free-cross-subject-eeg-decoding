"""Build the existing Kaggle notebook from the shared, hash-pinned local runner."""
import ast
import base64
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZIP_STORED,ZipFile,ZipInfo

ROOT=Path(__file__).resolve().parents[1]
PACKAGE=("__init__.py","model.py","training.py","protocol.py","data.py","evaluation.py",
         "reference_data.py","reference_augmentation.py","reference_study.py","reference_preflight.py")
FILES=[f"src/neurovit/{name}" for name in PACKAGE]+[
    "configs/reference_amplitude_mixing.json","configs/reference_data_pins.json",
    "scripts/run_reference_study.py","scripts/reference_parallel.py","scripts/reference_diagnostics.py",
    "scripts/reference_reporting.py","docs/reference_analysis_plan.md"]


def sources():
    packed=io.BytesIO()
    with ZipFile(packed,"w") as z:
        for path in FILES:
            # Store bytes without DEFLATE so the embedded package hash is stable
            # across Python/zlib builds as well as across repeated notebook builds.
            z.writestr(ZipInfo(path),(ROOT/path).read_bytes(),compress_type=ZIP_STORED)
    blob=packed.getvalue()
    sha=hashlib.sha256(blob).hexdigest()
    b64=base64.b64encode(blob).decode()
    chunks="\n".join(f"    {b64[i:i+110]!r}" for i in range(0,len(b64),110))
    bootstrap=f"""# CELL 1 - FROZEN STUDY SOURCE (NO TRAINING)
# This package contains the exact local model, protocol, runner and input pins.
import os
os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
import base64, hashlib, io, json, sys, zipfile
from pathlib import Path
SOURCE_SHA256 = {sha!r}
SOURCE = (
{chunks}
)
package_bytes = base64.b64decode(SOURCE, validate=True)
if hashlib.sha256(package_bytes).hexdigest() != SOURCE_SHA256:
    raise ValueError('Embedded project source failed its hash check')
CODE_ROOT = Path('/kaggle/temp/neurovit_reference_mixing_source') / SOURCE_SHA256[:16]
CODE_ROOT.mkdir(parents=True, exist_ok=True)
with zipfile.ZipFile(io.BytesIO(package_bytes)) as bundle:
    if sorted(bundle.namelist()) != sorted({FILES!r}):
        raise ValueError('Unexpected file in the embedded source bundle')
    for member in bundle.namelist():
        path = CODE_ROOT / member
        path.parent.mkdir(parents=True, exist_ok=True)
        blob = bundle.read(member)
        if path.exists() and path.read_bytes() != blob:
            raise ValueError('Embedded source conflicts with an existing runtime file')
        path.write_bytes(blob)
if 'neurovit' in sys.modules:
    loaded = Path(sys.modules['neurovit'].__file__).resolve()
    if CODE_ROOT.resolve() not in loaded.parents:
        raise RuntimeError('Restart this session to clear the previously loaded project package')
for path in (CODE_ROOT / 'src', CODE_ROOT / 'scripts'):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))
print('Verified project source:', SOURCE_SHA256)
"""
    return [
        bootstrap,
        """# CELL 2 - STUDY CONFIGURATION (NO TRAINING)
# Require a Tesla T4 and confirm OpenBMI is primary. The other four cohorts are evaluated separately.
import torch
from neurovit.reference_augmentation import folds
from neurovit.reference_data import STUDY, sha_file
from run_reference_study import (completed_job_status, open_study, run_guarded_preflight,
                                 verify_backup_restore, write_guarded_report)
from reference_parallel import dual_t4_parity_ready, run_dual_t4_parity, run_next_batch
CONFIG = json.loads((CODE_ROOT/'configs/reference_amplitude_mixing.json').read_bytes())
INPUT_PINS = json.loads((CODE_ROOT/'configs/reference_data_pins.json').read_bytes())
if not torch.cuda.is_available():
    raise RuntimeError('Enable a Kaggle T4 accelerator for this preflight')
DEVICE = torch.device('cuda:0')
if 'T4' not in torch.cuda.get_device_name(DEVICE):
    raise RuntimeError('Use the planned Kaggle Tesla T4 runtime')
assert CONFIG['datasets']['lee2019_mi']['role'] == 'primary'
assert len(folds(CONFIG)) == 32
print(CONFIG['title'])
print(CONFIG['question'])
print(torch.cuda.get_device_name(DEVICE), '| OpenBMI primary; four separate LOSO cohorts')
""",
        """# CELL 3 - VERIFY THE FIVE PREPARED INPUTS (NO TRAINING)
# The published input may expose the five folders directly or retain their upload ZIP.
INPUT = Path('/kaggle/input')
FOLDERS = {}
for key, expected in INPUT_PINS.items():
    hits = [p.parent for p in INPUT.rglob(key + '/manifest.json') if sha_file(p) == expected]
    if len(hits) > 1:
        raise ValueError('Multiple matching inputs for ' + key)
    if hits:
        FOLDERS[key] = hits[0]
if len(FOLDERS) != len(INPUT_PINS):
    import shutil
    matches = list(INPUT.rglob('neurovit_reference_mixing_data.zip'))
    if len(matches) != 1 or FOLDERS:
        raise RuntimeError('Attach the frozen five-cohort reference mixing dataset')
    data_root = Path('/kaggle/temp/neurovit_reference_mixing_data') / SOURCE_SHA256[:16]
    with zipfile.ZipFile(matches[0]) as bundle:
        members = {f'{key}/{n}' for key in INPUT_PINS for n in ('manifest.json','events.json','epochs.npy')}
        if set(bundle.namelist()) != members:
            raise ValueError('Unexpected dataset archive members')
        for key, expected in INPUT_PINS.items():
            if hashlib.sha256(bundle.read(f'{key}/manifest.json')).hexdigest() != expected:
                raise ValueError('Dataset manifest pin differs for ' + key)
        for member in sorted(members):
            path = data_root / member
            path.parent.mkdir(parents=True, exist_ok=True)
            if not path.is_file():
                stage = path.with_suffix(path.suffix + '.stage')
                with bundle.open(member) as source, stage.open('wb') as dest:
                    shutil.copyfileobj(source, dest, 8*1024**2)
                stage.replace(path)
    FOLDERS = {key: data_root/key for key in INPUT_PINS}
RESULT_ROOT = Path('/kaggle/working') / STUDY
RUNNER = open_study(CONFIG, INPUT_PINS, FOLDERS, RESULT_ROOT, DEVICE)
for key in CONFIG['datasets']:
    data = RUNNER.load_dataset(key)
    print(key, CONFIG['datasets'][key]['role'], data.X.shape)
""",
        """# CELL 4 - FROZEN JOB PLAN (NO TRAINING)
# Check the fixed job and fit counts. Save this run directory path for resume and backup.
assert len(RUNNER.jobs) == 96
assert sum(len(RUNNER.conditions(f)) for f, _ in RUNNER.jobs) == 342
print('32 participant folds | 96 paired fold/seed jobs | 342 planned fits')
print('IV-2a adds the two matched-distortion conditions.')
print('Content-addressed study directory:', RUNNER.root)
""",
        """# CELL 5 - PREFLIGHT ONLY
# Verify all source panels, actual EEG augmentation and short source-only smoke fits.
# Synthetic isolation checks use artificial held-out labels. No real target scores.
# Full preflight also checks parity when two T4s are visible. The separate switch refreshes parity alone.
RUN_PREFLIGHT = False
RUN_DUAL_T4_PARITY = False
if RUN_PREFLIGHT:
    proof = run_guarded_preflight(RUNNER)
    print('PREFLIGHT PASSED', proof['verified_folds'], 'folds |', proof['planned_fits'], 'planned fits')
if RUN_DUAL_T4_PARITY or (RUN_PREFLIGHT and torch.cuda.device_count() >= 2):
    run_dual_t4_parity(RUNNER, FOLDERS)
if not RUN_PREFLIGHT and not RUN_DUAL_T4_PARITY:
    print('Set RUN_PREFLIGHT = True for setup, or RUN_DUAL_T4_PARITY = True to refresh only GPU parity.')
""",
        """# CELL 6 - CHECK PREFLIGHT STATUS (NO TRAINING)
# A restored preflight must match the current runtime. Dual-T4 parity also depends on the GPU assignment.
proof_file = RUNNER.root / 'preflight.json'
if proof_file.is_file():
    proof = json.loads(proof_file.read_bytes())
    print('Current runtime preflight:', proof.get('identity') == RUNNER.identity and proof.get('passed'))
else:
    print('This runtime has no completed preflight report yet.')
if torch.cuda.device_count() >= 2:
    print('Current dual-T4 parity:', dual_t4_parity_ready(RUNNER))
""",
        """# CELL 7 - NEXT PAIRED STUDY BATCH AND AUTOMATIC BACKUP (MANUAL OPT-IN)
# Leave execution disabled during setup. With dual T4 enabled, this switch can start up to two independent jobs.
EXECUTE_NEXT_PAIRED_BATCH = False
USE_BOTH_T4S = True
if EXECUTE_NEXT_PAIRED_BATCH:
    run_next_batch(RUNNER, FOLDERS, use_both=USE_BOTH_T4S)
else:
    print('Study execution is disabled.')
""",
        """# CELL 8 - VERIFY COMPLETED JOBS (NO TRAINING)
completed, diagnosed = completed_job_status(RUNNER)
print('Verified paired jobs:', len(completed), '/', len(RUNNER.jobs))
print('Recent planned-order completions:', completed[-5:])
print('Jobs with verified source-only fitting diagnostics:', len(diagnosed), '/', len(completed))
if diagnosed:
    print('Most recent in plan order:', diagnosed[-1])
# After the first scheduled OpenBMI batch, opt in once to rehearse a restore.
VERIFY_BACKUP_RESTORE = False
if VERIFY_BACKUP_RESTORE:
    receipt = verify_backup_restore(RUNNER)
    print('BACKUP RESTORE VERIFIED', receipt['verified_jobs'], 'jobs | SHA-256:', receipt['sha256'])
""",
        """# CELL 9 - DESCRIPTIVE REPORT (NO TRAINING)
# Score complete cohorts using verified predictions. The OpenBMI sensitivity checks reuse those predictions.
report = write_guarded_report(RUNNER)
for key, row in report['datasets'].items():
    print(key, '|', row['role'], '| complete:', row['complete'])
primary = report['datasets'][report['primary_dataset']]
if primary['complete']:
    scope = primary['scopes'][report['primary_scope']]
    effect = scope['paired'][report['primary_contrast']]
    print(f"OpenBMI primary effect (Cz minus CAR): {effect['mean_pp']:+.2f} percentage points")
    for arm, metrics in scope['absolute'].items():
        print(f"{arm} | absolute worst-class recall: {100 * metrics['worst_class_recall']:.2f}%")
    for name in ('session_1', 'session_2', 'without_high_amplitude_flag'):
        value = primary['scopes'][name]['paired'][report['primary_contrast']]['mean_pp']
        print(f"OpenBMI {name} | sensitivity effect: {value:+.2f} percentage points")
print('Paper tables:', RUNNER.root / 'paper_results.json', RUNNER.root / 'participant_seed_results.csv')
print('Results remain separate by dataset. Incomplete cohorts are withheld from summaries.')
""",
    ] + [(ROOT / "notebooks/reporting" / name).read_text(encoding="utf-8")
         for name in ("thesis_metrics.py", "thesis_figures.py")]


def main():
    path=ROOT/"notebooks/neurovit.ipynb"
    notebook=json.loads(path.read_bytes())
    cells=sources()
    if len(notebook["cells"])!=len(cells):
        raise ValueError("Unexpected canonical notebook cell count")
    for cell,source in zip(notebook["cells"],cells,strict=True):
        ast.parse(source)
        cell.update(cell_type="code",source=source.splitlines(keepends=True),execution_count=None,outputs=[])
    staged=path.with_suffix(".ipynb.stage")
    staged.write_text(json.dumps(notebook,indent=1,ensure_ascii=False)+"\n",encoding="utf-8")
    staged.replace(path)
    print(path)


if __name__=="__main__":
    main()
