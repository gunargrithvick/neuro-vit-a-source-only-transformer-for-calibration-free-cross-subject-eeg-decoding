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

The [cohort scores](docs/results/cohort_metrics.csv), [participant-by-seed scores](docs/results/participant_seed_metrics.csv), [cross-dataset comparison](docs/results/cross_dataset_wcr_contrasts.png), and [reporting manifest](docs/results/reporting_manifest.json) are available here. OpenBMI worst-class recall was 53.29% with original EEG, 52.84% with CAR mixing, and 53.78% with Cz mixing. The paired Cz-minus-CAR difference was +0.95 percentage points on OpenBMI and −1.82 points on IV-2a.

The repository includes the experiment code, notebook, frozen configuration, and derived reports. Original and prepared EEG, individual trial predictions, trained checkpoints, and complete run backups are stored separately. Notebook Cells 10–11 require the verified complete backup to regenerate the figures and metrics.

## Local execution

Create the environment in PowerShell from the project directory:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -B -m pytest
```

After putting the five pinned prepared datasets under `data/processed/reference_amplitude_mixing/`, run:

```powershell
$env:PYTHONPATH = 'src'
.\.venv\Scripts\python.exe -B scripts/run_reference_study.py preflight
.\.venv\Scripts\python.exe -B scripts/run_reference_study.py report
```

Preflight verifies the five input archives, all 32 source selection panels, the previously observed shared-gate fallback, the IV-2a matched-distortion operation and bounded source-only smoke fits. A synthetic target-mutation check tests whether changing held-out data changes source fitting or bypasses the prediction seal. An actual study job requires `run-next --execute-frozen` and a successful preflight in the same environment. Results are namespaced by configuration, code, inputs and environment.

The raw-to-prepared path uses `scripts/fetch_reference_recordings.py` for the pinned Weibo, Dreyer and Zhou releases. The OpenBMI and IV-2a preparation paths use the verified existing raw recording inventories. Run `scripts/prepare_reference_data.py` from the same environment to reproduce the guarded 4–38 Hz, 128 Hz inputs. The data pins in `configs/reference_data_pins.json` bind the release used by this experiment.

The [recording inventories](docs/input_manifests/) list the source URLs, expected checksums, and relative paths. Obtain recordings under the providers' terms. Copy the OpenBMI inventory to `data/raw/verified_downloads.json`, the IV-2a inventory to `data/raw/compact_mi/raw_manifest.json`, and the reference manifest to `../Reference Papers/reference_manifest.json` before raw-data preparation. The reference manifest includes bibliographic links and the audited channel order used for Dreyer.

## Kaggle execution

The canonical `notebooks/neurovit.ipynb` embeds the same hash-verified local source. Its data cell verifies the five prepared input manifests and their contents. Cells 1–4 prepare the environment and plan without fitting. Cell 5 runs only preflight when explicitly enabled. Cell 7 runs up to two paired jobs when explicitly enabled. The study cell defaults to disabled. Cells 8–9 verify completed artifacts and summarize complete cohorts.

With `USE_BOTH_T4S = True`, Cell 7 assigns the next two pending paired jobs to separate processes. Each process sees one T4 as `cuda:0`, validates the current preflight identity, and runs the complete paired fit with the original seed and batch size. Workers stage their artifacts separately. The notebook publishes and backs up each verified completion while holding the writer lock. A completed job can be reused from the single-GPU scheduler under the same runtime identity. Set `USE_BOTH_T4S = False` to run one job at a time. The equivalent local option is `run-next --execute-frozen --device cuda:0 --use-both-t4s` on a system with two T4s.

With two T4s, Cell 5 also checks that both workers produce identical model-state and prediction hashes on the same synthetic source-only fit. Cell 7 requires that parity proof for the current GPU assignment and environment. If Cell 6 shows that an existing study preflight is current but the GPU parity proof is missing or stale, set `RUN_DUAL_T4_PARITY = True` in Cell 5 to refresh just that check. Locally, use `preflight --device cuda:0 --use-both-t4s` to generate both proofs.

After a job completes, its selected checkpoints are evaluated on a fixed panel of up to 12 unaugmented trials per source-training participant and class, and on all source-validation trials. The `source_diagnostics.json` report records balanced accuracy, worst-class recall, both class recalls, predicted class counts, cross-entropy, and existing learning histories. Scores are also broken down by source participant. These diagnostics are observational and run after checkpoint selection. Cell 8 shows their availability. If an interruption leaves a verified job without this report, the next Cell 7 execution regenerates it from the frozen checkpoint using source data only. Final reporting is refused until every verified job has a matching diagnostic.

Cell 7 and the local `run-next --execute-frozen` command automatically archive the run after each completed job. Each archive is checked against the live file names and SHA-256 hashes before reuse or publication. The archive keeps the run-ID directory and excludes the transient writer marker. An operating-system lock prevents simultaneous writers and allows recovery after a process exits. An older PID-only marker is cleared only if its owner can be confirmed absent. On Kaggle, download the printed ZIP from Output for a copy independent of the active session.

After the first scheduled OpenBMI batch, run Cell 8 with `VERIFY_BACKUP_RESTORE = True` once. It restores the ZIP into scratch space, verifies its exact completed-job set and hashes, and checks any available source diagnostics against the live files. It uses neither target scores nor new fits. Locally the equivalent command is `verify-backup --device cuda:0` for a matching GPU run. If a same-count backup holds different completed jobs, the old ZIP is preserved under `backups/<run-id>/history` before the replacement is published.

The [dated analysis plan](docs/reference_analysis_plan.md) governs Cell 9 and the local `report` command. They produce the original `study_report.json`, a `paper_results.json` summary, and `participant_seed_results.csv` with absolute scores. The supplementary OpenBMI session and amplitude-flag checks reuse fixed predictions. Complete cohorts alone contribute results, with every incomplete cohort's missing jobs listed.

Earlier exploratory code and outputs are not part of this project or its reporting path. OpenBMI was used during earlier development, which remains disclosed when interpreting the frozen augmentation study. Class-linked visual cues and, in Dreyer, feedback are part of the recorded task; the analysis is limited to decoding within those recorded task designs.
