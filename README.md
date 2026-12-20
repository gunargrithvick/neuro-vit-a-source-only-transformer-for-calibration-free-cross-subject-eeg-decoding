# Neuro-ViT: Calibration-Free Deep Learning for Cross-Subject EEG Decoding

This exploratory study compares common average reference (CAR) with Cz referencing during source-only Fourier amplitude mixing. In each policy, the donor and recipient use the same reference during mixing, and the output is returned to CAR. The primary outcome is the participant-level difference in worst-class recall (Cz minus CAR), averaged across paired training seeds. Real-only CAR is the unaugmented comparison.

| Cohort | Role | Participants | Retained trials | Folds | Pinned recording source |
| --- | --- | ---: | ---: | ---: | --- |
| OpenBMI | Primary participant-grouped evaluation | 54 | 10,728 | 3 | [NEMAR nm000338 v1.0.5](https://data.nemar.org/nm000338/v1.0.5/manifest.json) |
| BCI Competition IV-2a | Supporting LOSO and matched distortion | 9 | 2,346 | 9 | [BNCI catalogue, entry 001-2014](https://bnci-horizon-2020.eu/database/data-sets) |
| Weibo2014 | Supporting LOSO | 10 | 1,580 | 10 | [NEMAR nm000146 v1.0.3](https://data.nemar.org/nm000146/v1.0.3/manifest.json) |
| Dreyer2023C | Additional LOSO with recording-phase reporting | 6 | 1,440 | 6 | [NEMAR nm000250 v1.0.5](https://data.nemar.org/nm000250/v1.0.5/manifest.json) |
| Zhou2016 | Supplementary exploratory LOSO | 4 | 1,185 | 4 | [NEMAR nm000115 v1.0.0](https://data.nemar.org/nm000115/v1.0.0/manifest.json) |

The cohorts are trained and reported separately. All sessions and runs stay with their participants. Normalization, donor selection, and mixing-strength selection use source training only. Checkpoint selection uses source validation. Held-out EEG receives fixed offline preprocessing and inference. Predictions are sealed before held-out labels are used for scoring. The decision rule is fixed across all runs: a right-hand probability strictly above 0.5 predicts right, and an exact tie predicts left. The 0.5 cutoff is the conventional two-class decision boundary and was fixed for the paired comparison. It was never optimized for worst-class recall.

## Choose what to reproduce

- [Replay the completed results](#replay-the-completed-results) to verify the archived predictions and regenerate the tables and figures on a CPU. No EEG recording downloads are needed.
- [Run the experiment from scratch](#run-the-experiment-from-scratch) to obtain the original recordings, reconstruct all five frozen inputs, and train all 342 models across 96 paired jobs. This requires storage for the recordings and access to a CUDA GPU. The original run used Tesla T4s.

The [cohort scores](docs/results/cohort_metrics.csv), [participant-by-seed scores](docs/results/participant_seed_metrics.csv), [figures and checksums](docs/results/), and [study summary](docs/results/paper_results.json) are available directly in the repository. OpenBMI worst-class recall was 53.29% with real-only CAR, 52.84% with CAR mixing, and 53.78% with Cz mixing. The paired Cz-minus-CAR difference was +0.95 percentage points on OpenBMI and −1.82 points on IV-2a.

## Get the repository

Install Git and Python 3.12. The local commands below use Windows PowerShell. Run them in the repository root, in the same terminal. To use Bash on Linux, create the environment with `python3.12 -m venv .venv` and use `.venv/bin/python` instead of `$python`. Set `PYTHONPATH` with `export PYTHONPATH=src` and pass each inline Python block to the interpreter with `<<'PY'` and a closing `PY` line. For preparing the pinned inputs, prefer the recorded Windows environment.

```powershell
git clone https://github.com/gunargrithvick/neuro-vit-a-source-only-transformer-for-calibration-free-cross-subject-eeg-decoding.git neuro-vit
Set-Location neuro-vit
```

## Replay the completed results

### 1. Install the CPU reporting environment

```powershell
py -3.12 -m venv .venv
$python = '.\.venv\Scripts\python.exe'
& $python -m pip install -r requirements.txt 'matplotlib==3.11.2'
& $python -m pip check
```

### 2. Download and verify the two assets

The commands below download both ZIPs and verify their SHA-256 checksums. The completed-run ZIP contains the saved checkpoints, sealed predictions, split records, diagnostics, and reports. The metadata ZIP contains the five prepared manifests and event tables. [Release page](https://github.com/gunargrithvick/neuro-vit-a-source-only-transformer-for-calibration-free-cross-subject-eeg-decoding/releases/tag/paper-reproduction)

```powershell
$repro = 'results/reproduction'
New-Item -ItemType Directory -Force -Path $repro -ErrorAction Stop | Out-Null
$release = 'https://github.com/gunargrithvick/neuro-vit-a-source-only-transformer-for-calibration-free-cross-subject-eeg-decoding/releases/download/paper-reproduction'
$completedName = 'neurovit-backup-25087ea076cfe477-96-automatic.zip'
$metadataName = 'neurovit-reporting-metadata.zip'
$completed = Join-Path $repro $completedName
$metadata = Join-Path $repro $metadataName
Invoke-WebRequest -Uri "$release/$completedName" -OutFile $completed -UseBasicParsing -ErrorAction Stop
Invoke-WebRequest -Uri "$release/$metadataName" -OutFile $metadata -UseBasicParsing -ErrorAction Stop
if ((Get-FileHash -LiteralPath $completed -Algorithm SHA256 -ErrorAction Stop).Hash -ne '0a135f0efd46aa37e5507c639c3511d245bba8da031ea205bbb23d87321d58aa') {
    throw 'Completed-run ZIP checksum mismatch'
}
if ((Get-FileHash -LiteralPath $metadata -Algorithm SHA256 -ErrorAction Stop).Hash -ne '84fa2f29cf7c633b071ee3c73f297a82cb6236fbb8fefbbd03738f57ff0589a8') {
    throw 'Reporting metadata ZIP checksum mismatch'
}
Expand-Archive -LiteralPath $metadata -DestinationPath "$repro/inputs" -Force
```

### 3. Regenerate the tables and figures

```powershell
$env:MPLBACKEND = 'Agg'
@'
import json
import runpy
import sys
from pathlib import Path

root = Path.cwd()
sys.path.insert(0, str(root / 'src'))
repro = root / 'results/reproduction'
config = json.loads((root / 'configs/reference_amplitude_mixing.json').read_bytes())
pins = json.loads((root / 'configs/reference_data_pins.json').read_bytes())
scope = {
    'CONFIG': config,
    'INPUT_PINS': pins,
    'RESULT_ROOT': root / 'results/reference_amplitude_mixing',
    'REPORT_ARCHIVE_OVERRIDE': repro / 'neurovit-backup-25087ea076cfe477-96-automatic.zip',
    'FOLDERS': {key: repro / 'inputs' / key for key in pins},
}
scope = runpy.run_path(str(root / 'notebooks/reporting/thesis_metrics.py'), init_globals=scope)
runpy.run_path(str(root / 'notebooks/reporting/thesis_figures.py'), init_globals=scope)
'@ | & $python -B -
```

The replay verifies 96 completed jobs and 534 artifact hashes, then writes two CSVs, 26 plots, and a new reporting manifest under `results/neurovit_thesis_reporting/25087ea076cfe477/`. Compare the CSVs and the figure checksums with [the committed reporting manifest](docs/results/reporting_manifest.json). Figure rendering may vary with the plotting environment.

For the same replay on Kaggle, import [the canonical notebook](notebooks/neurovit.ipynb) and attach the intact completed-run ZIP and the **extracted** metadata folders as an input. Keep the five dataset directory names. Start a fresh session and run **Cells 1, 10, and 11** in that order. The waveform input is unnecessary for this replay. Attach a single copy of the reporting inputs to avoid duplicate manifest matches.

## Run the experiment from scratch

### 1. Set up preprocessing and run the tests

Use the recorded [Windows preprocessing environment](configs/environments/local_cpu.json) as the reference. The following commands pin the array and signal-processing packages used for preparing the inputs. If you already created `.venv` for replay, reuse it and run the installation commands below.

```powershell
py -3.12 -m venv .venv
$python = '.\.venv\Scripts\python.exe'
& $python -m pip install -r requirements.txt 'numpy==2.5.4' 'scipy==1.18.1'
& $python -m pip check
$env:PYTHONPATH = 'src'
& $python -B -m pytest
```

### 2. Download the five cohorts and check the prepared inputs

Start with at least 80 GiB free for raw recordings, prepared arrays, and working copies. OpenBMI alone requires about 60.4 GiB of downloads. Obtain and use recordings under the providers' terms. The [input inventories](docs/input_manifests/) give the exact file URLs and checksums for OpenBMI and IV-2a, and the Dreyer recording and channel audit. The second download command fetches the pinned Weibo2014, Dreyer2023C, and Zhou2016 releases from NEMAR. Run preparation once both download commands succeed.

```powershell
& $python -B scripts/fetch_reference_recordings.py --dataset lee2019_mi --dataset bnci2014_001
& $python -B scripts/fetch_reference_recordings.py
& $python -B scripts/prepare_reference_data.py --workers 1
```

If a transfer times out, rerun the same fetch command to reuse completed files. You can reduce concurrency with `--workers 1`. For a repeatedly interrupted OpenBMI transfer, find that `.mat` file in [the OpenBMI inventory](docs/input_manifests/verified_downloads.json). Download its `source_object_url` separately. If NEMAR is unavailable, the [original GigaDB dataset](https://gigadb.org/dataset/100542) is also available through the [mirror used by MOABB](https://github.com/NeuroTechX/moabb/blob/develop/moabb/datasets/Lee2019.py). Append the part of the NEMAR URL after `sourcedata/` to `https://s3.ap-northeast-1.wasabisys.com/gigadb-datasets/live/pub/10.5524/100001_101000/100542/`. Verify `expected_bytes` and `expected_sha256` for each recovered file and place it at `data/raw/<relative_path>`. Rerun the original fetch command to validate the recovered files against the unchanged inventory.

If you already have the exact prepared data, skip the download and preparation commands and place the five dataset folders under `data/processed/reference_amplitude_mixing/`. Each contains `epochs.npy`, `events.json`, and `manifest.json`. Run the following read-only check before moving the inputs to a GPU session. It compares the manifests with the frozen pins and checks the full array and event-file hashes. Resolve any mismatch before training. The frozen data pins should be kept as supplied.

```powershell
@'
import json
from pathlib import Path
from neurovit.reference_data import load_prepared

config = json.loads(Path('configs/reference_amplitude_mixing.json').read_bytes())
pins = json.loads(Path('configs/reference_data_pins.json').read_bytes())
root = Path('data/processed/reference_amplitude_mixing')
for key in pins:
    data = load_prepared(root / key, key, config, pins)
    print('Verified', key, data.X.shape)
'@ | & $python -B -
```

### 3. Choose one GPU route

The [recorded T4 environment](configs/environments/kaggle_t4.json) was Linux with Python 3.12.13, PyTorch 2.10.0+cu128, NumPy 2.0.2, SciPy 1.16.3, and scikit-learn 1.6.1. This is an inventory of the original environment. Runtime differences can change fitted weights and predictions. Use the archived replay when you need to verify the exact completed results.

#### Kaggle with one or two Tesla T4s

The notebook can use all five prepared folders as an input, or one ZIP containing those folders. To make the ZIP locally, run the following after all five datasets verify. The archive contains the 15 required files and uses ZIP64 for the large OpenBMI array.

```powershell
@'
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

root = Path('data/processed/reference_amplitude_mixing')
keys = json.loads(Path('configs/reference_data_pins.json').read_bytes())
archive = Path('results/neurovit_reference_mixing_data.zip')
archive.parent.mkdir(parents=True, exist_ok=True)
with ZipFile(archive, 'x', compression=ZIP_DEFLATED, compresslevel=1, allowZip64=True) as out:
    for key in keys:
        for name in ('manifest.json', 'events.json', 'epochs.npy'):
            member = f'{key}/{name}'
            out.write(root / member, member)
print(archive.resolve())
'@ | & $python -B -
```

1. Import [the canonical notebook](notebooks/neurovit.ipynb) into Kaggle and select a Tesla T4 accelerator. Where permitted by the dataset terms, make the prepared folders or ZIP a private Kaggle input for your run. Attach one complete copy. The workflow embeds its own verified project source. Keep the report-only metadata input detached for training so that its manifests cannot be mistaken for prepared waveform folders.
2. Run **Cells 1–4** in order. Check that Cell 3 verifies all five inputs and that Cell 4 prints **32 folds, 96 paired jobs, and 342 fits**. Record the printed run directory.
3. Set `RUN_PREFLIGHT = True` in **Cell 5** and run it. This checks all 32 source-only panels, the augmentation and matched-distortion rules, and short source-only smoke fits. If two T4s are visible it also checks that their synthetic model-state and prediction hashes agree. Run **Cell 6** to confirm the preflight is current.
4. In **Cell 7**, set `EXECUTE_NEXT_PAIRED_BATCH = True`. Set `USE_BOTH_T4S = False` for one job per execution, or keep it `True` for up to two independent jobs on two T4s. Each worker runs its own complete paired job with the frozen seed and batch size. Re-run Cell 7 to advance. It verifies completed work before reusing it and writes an automatic backup after each job.
5. Run **Cell 8** to check progress. After the first completed batch, run it once with `VERIFY_BACKUP_RESTORE = True` to test the current ZIP in scratch space. At the end, confirm that all **96 jobs and all 96 source diagnostics** verify.
6. Run **Cell 9** for a newly trained run. The report is written under the run directory from Cell 4. Use **Cells 10–11** only for the original completed-run replay.

#### Local CUDA GPU

From the repository root, use a separate environment for training so that the GPU dependencies do not replace the Windows preprocessing pins. Match the original runtime as closely as practical. These PowerShell commands install the recorded main training packages. The CUDA wheel uses a compatible NVIDIA driver. [PyTorch installation instructions](https://pytorch.org/get-started/previous-versions/)

```powershell
py -3.12 -m venv .venv/gpu
$gpuPython = '.\.venv\gpu\Scripts\python.exe'
& $gpuPython -m pip install 'torch==2.10.0' --index-url https://download.pytorch.org/whl/cu128
& $gpuPython -m pip install 'numpy==2.0.2' 'scipy==1.16.3' 'scikit-learn==1.6.1' -r requirements.txt
& $gpuPython -m pip check
& $gpuPython -c "import torch; assert torch.cuda.is_available(); print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0))"
$env:PYTHONPATH = 'src'
& $gpuPython -B scripts/run_reference_study.py preflight --device cuda:0
```

Run the next command once per job, until the runner prints `All paired jobs complete`. Keep the same device setting for the duration of the run. On a system with two T4s, append `--use-both-t4s` to both `preflight` and `run-next` to use two independent workers with a parity check.

```powershell
& $gpuPython -B scripts/run_reference_study.py run-next --execute-frozen --device cuda:0
```

After the first completed job, use `verify-backup` to verify the generated ZIP against the live files. After all 96 jobs, run `report`. The commands print the run path under `results/reference_amplitude_mixing/`.

```powershell
& $gpuPython -B scripts/run_reference_study.py verify-backup --device cuda:0
& $gpuPython -B scripts/run_reference_study.py report --device cuda:0
```

### 4. Resume an interrupted study

Each successful job produces an archive such as `neurovit-backup-<run-id>-<completed-count>-automatic.zip`. Save the latest archive and its printed SHA-256 outside the active session. On Kaggle, download it from Output. The backup contains the run directory and omits the temporary writer marker. Keep the prepared EEG input separately.

- **If the run directory is still present**, reopen the same notebook and input in the same runtime, run Cells 1–4, confirm the same run ID, and verify completions in Cell 8. On a local machine, use the same environment and repository. The scheduler continues at the first unverified job.
- **If the run directory was lost**, verify the saved ZIP's SHA-256 against the recorded value. Check that its single top-level directory matches the expected run ID. On Kaggle, run Cells 1–4 to obtain the expected path. Attach the ZIP as a private backup input and extract it into the **parent** of the printed run directory. From a terminal, use `python -m zipfile -e <backup.zip> <parent-of-run-directory>`. Locally, the parent is `results/reference_amplitude_mixing/`. Use an empty destination and keep any existing partial run separate during recovery.
- **Before scheduling another job**, copy the same ZIP into `<parent-of-run-directory>/backups/<run-id>/` under its original filename. Run Cell 8 with `VERIFY_BACKUP_RESTORE = True`, or run local `verify-backup` using the training device. Verify that the completed-job count agrees with the archive filename. The run ID must match the backup. A different input, project, or runtime can create a new ID. If Cell 6 shows that only the dual-T4 parity check is stale, set `RUN_PREFLIGHT = False` and `RUN_DUAL_T4_PARITY = True` in Cell 5 to refresh it.

The [dated analysis plan](docs/reference_analysis_plan.md) defines reporting. The local `report` command and Cell 9 write `study_report.json`, `paper_results.json`, and `participant_seed_results.csv`. Incomplete cohorts are withheld from the summaries and their missing jobs are listed. Source diagnostics are measured after checkpoint selection using the saved weights. If a verified job is missing its source diagnostics, the next job command recreates them using source data.

OpenBMI was used earlier in development. The frozen comparison is exploratory. The recordings include class-linked visual cues and, for Dreyer, feedback, so the interpretation applies to decoding within the recorded task designs.
