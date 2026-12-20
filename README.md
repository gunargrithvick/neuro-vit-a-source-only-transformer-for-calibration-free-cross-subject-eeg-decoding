# Neuro-ViT: Calibration-Free Deep Learning for Cross-Subject EEG Decoding

This exploratory study compares using common average reference (CAR) versus Cz on both donor and recipient during source-only Fourier amplitude mixing. Both policies return their outputs to the same final CAR convention. The primary contrast is Cz mixing minus CAR mixing in participant-level worst-class recall, averaged across paired seeds. Real-only CAR provides the unaugmented comparison.

| Cohort | Role | Participants | Retained trials | Folds |
| --- | --- | ---: | ---: | ---: |
| OpenBMI | Primary participant-grouped evaluation | 54 | 10,728 | 3 |
| BCI Competition IV-2a | Supporting LOSO and matched distortion | 9 | 2,346 | 9 |
| Weibo2014 | Supporting LOSO | 10 | 1,580 | 10 |
| Dreyer2023C | Additional LOSO with recording-phase reporting | 6 | 1,440 | 6 |
| Zhou2016 | Supplementary exploratory LOSO | 4 | 1,185 | 4 |

The plan contains 96 paired fold/seed jobs and 342 fits. Train and report each dataset separately. All sessions and runs stay with their participants. Only source training supplies normalization, donor trials and mixing strength. Source validation supplies checkpoint selection. The held-out inputs receive fixed offline preprocessing and inference. Label-free predictions are sealed before scoring.

## Completed study

The [cohort scores](docs/results/cohort_metrics.csv), [participant-by-seed scores](docs/results/participant_seed_metrics.csv), and [figures](docs/results/) can be inspected after cloning, without data downloads or training. The [study summary](docs/results/paper_results.json) includes the paired uncertainty and sensitivity analyses. OpenBMI worst-class recall was 53.29% with original EEG, 52.84% with CAR mixing, and 53.78% with Cz mixing. The paired Cz-minus-CAR difference was +0.95 percentage points on OpenBMI and −1.82 points on IV-2a.

The [reporting manifest](docs/results/reporting_manifest.json) lists the 28 artifacts exported by the reporting notebook and their checksums. The study summary is a separate export from the same completed run.

### Replay the completed results

Download the original completed run and the matching reporting metadata from the [paper reproduction release](https://github.com/gunargrithvick/neuro-vit-a-source-only-transformer-for-calibration-free-cross-subject-eeg-decoding/releases/tag/paper-reproduction). The release contains the exact saved predictions, all 342 checkpoints, diagnostics, the five input manifests and event tables, SHA-256 checksums, and step-by-step instructions for regenerating the metrics and figures locally or on Kaggle.

Use notebook Cells 1, 10 and 11 on Kaggle with the release assets attached, or follow the local CPU reporting commands in the release notes. The replay verifies 96 completed jobs and 534 artifact hashes and requires no EEG waveform downloads. Original and prepared EEG waveforms are obtained from the dataset providers using the instructions below. To score a newly trained run, use the local `report` command or Cell 9.

## Reproduce a new run

Clone this repository and run these commands in PowerShell from its root. The tests use synthetic and small generated inputs and do not require the study recordings.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -B -m pytest
```

### Prepare input data

If you already have the pinned prepared data, place the five dataset folders under `data/processed/reference_amplitude_mixing/`. Each folder contains `manifest.json`, `events.json`, and `epochs.npy`. Otherwise, download the recordings from their providers and build the prepared data with these commands. OpenBMI alone requires about 60.4 GiB of downloads. Allow extra disk space for the other recordings, processed arrays, and backups. Obtain and use recordings under the providers' terms.

```powershell
$env:PYTHONPATH = 'src'
.\.venv\Scripts\python.exe -m pip install "numpy==2.5.4" "scipy==1.18.1"
.\.venv\Scripts\python.exe -B scripts/fetch_reference_recordings.py --dataset lee2019_mi --dataset bnci2014_001
.\.venv\Scripts\python.exe -B scripts/fetch_reference_recordings.py
.\.venv\Scripts\python.exe -B scripts/prepare_reference_data.py
```

The [input inventories](docs/input_manifests/) supply exact recording URLs and the Dreyer reference audit. The second fetch command downloads the pinned Weibo2014, Dreyer2023C, and Zhou2016 releases. The preparation stack above matches the recorded [Windows preprocessing environment](configs/environments/local_cpu.json). The runner checks all prepared inputs against [the frozen data pins](configs/reference_data_pins.json). If a checksum differs, check the release and software environment before proceeding.

### Train and report

The original experiment used Tesla T4 GPUs. See the [recorded training environment](configs/environments/kaggle_t4.json) for the CUDA-enabled PyTorch build and dependency versions. Use the same device choice for preflight, each training job, and reporting. A CPU is sufficient for tests and preparation. Hardware or software differences can change the exact scores.

```powershell
$env:PYTHONPATH = 'src'
.\.venv\Scripts\python.exe -B scripts/run_reference_study.py preflight --device cuda:0
# Repeat until the runner prints "All paired jobs complete".
.\.venv\Scripts\python.exe -B scripts/run_reference_study.py run-next --execute-frozen --device cuda:0
.\.venv\Scripts\python.exe -B scripts/run_reference_study.py report --device cuda:0
```

Preflight verifies five prepared inputs, 32 source-only selection panels, the shared fallback rule, matched distortion, and short smoke fits. A study run completes 96 jobs and 342 fits. Find the report files in the run directory printed by the command under `results/reference_amplitude_mixing/`. The runner names the directory using the configuration, code, inputs, and environment.

### Decision threshold

The experiment fixes the right-hand softmax cutoff at 0.5 for all folds, seeds, and conditions. A probability **strictly above** 0.5 predicts right. An exact tie predicts left. With two classes this picks the class with the larger score, apart from the defined tie rule. This conventional cutoff was kept fixed for a fair calibration-free comparison. Source validation chose which checkpoint to use. The study did not optimize a threshold for worst-class recall.

## Kaggle execution

Open [the canonical notebook](notebooks/neurovit.ipynb) on Kaggle with a T4 and attach the five prepared dataset folders as an input. Cell 3 also accepts a single `neurovit_reference_mixing_data.zip` containing just the three prepared files under each dataset folder. Run Cells 1–4, set `RUN_PREFLIGHT = True` in Cell 5, then run Cell 6 to confirm preflight. Set `EXECUTE_NEXT_PAIRED_BATCH = True` in Cell 7 and repeat it until all 96 jobs finish. Cells 8–9 verify and report the new run.

With `USE_BOTH_T4S = True`, Cell 7 assigns the next two pending paired jobs to separate processes. Each process sees one T4 as `cuda:0`, validates the current preflight identity, and runs the complete paired fit with the original seed and batch size. Workers stage their artifacts separately. The notebook publishes and backs up each verified completion while holding the writer lock. A completed job can be reused from the single-GPU scheduler under the same runtime identity. Set `USE_BOTH_T4S = False` to run one job at a time. The equivalent local option is `run-next --execute-frozen --device cuda:0 --use-both-t4s` on a system with two T4s.

With two T4s, Cell 5 also checks that both workers produce identical model-state and prediction hashes on the same synthetic source-only fit. Cell 7 requires that parity proof for the current GPU assignment and environment. If Cell 6 shows that an existing study preflight is current but the GPU parity proof is missing or stale, set `RUN_DUAL_T4_PARITY = True` in Cell 5 to refresh just that check. Locally, use `preflight --device cuda:0 --use-both-t4s` to generate both proofs.

After a job completes, its selected checkpoints are evaluated on a fixed panel of up to 12 unaugmented trials per source-training participant and class, and on all source-validation trials. The `source_diagnostics.json` report records balanced accuracy, worst-class recall, both class recalls, predicted class counts, cross-entropy, and existing learning histories. Scores are also broken down by source participant. These diagnostics are observational and run after checkpoint selection. Cell 8 shows their availability. If an interruption leaves a verified job without this report, the next Cell 7 execution regenerates it from the frozen checkpoint using source data only. Final reporting is refused until every verified job has a matching diagnostic.

Cell 7 and the local `run-next --execute-frozen` command automatically archive the run after each completed job. Each archive is checked against the live file names and SHA-256 hashes before reuse or publication. The archive keeps the run-ID directory and excludes the transient writer marker. An operating-system lock prevents simultaneous writers and allows recovery after a process exits. An older PID-only marker is cleared only if its owner can be confirmed absent. On Kaggle, download the printed ZIP from Output for a copy independent of the active session.

After the first scheduled OpenBMI batch, run Cell 8 with `VERIFY_BACKUP_RESTORE = True` once. It restores the ZIP into scratch space, verifies its exact completed-job set and hashes, and checks any available source diagnostics against the live files. It uses neither target scores nor new fits. Locally the equivalent command is `verify-backup --device cuda:0` for a matching GPU run. If a same-count backup holds different completed jobs, the old ZIP is preserved under `backups/<run-id>/history` before the replacement is published.

The [dated analysis plan](docs/reference_analysis_plan.md) governs Cell 9 and the local `report` command. They produce the original `study_report.json`, a `paper_results.json` summary, and `participant_seed_results.csv` with absolute scores. The supplementary OpenBMI session and amplitude-flag checks reuse fixed predictions. Complete cohorts alone contribute results, with every incomplete cohort's missing jobs listed.

Earlier exploratory code and outputs are not part of this project or its reporting path. OpenBMI was used during earlier development, which remains disclosed when interpreting the frozen augmentation study. Class-linked visual cues and, in Dreyer, feedback are part of the recorded task; the analysis is limited to decoding within those recorded task designs.
