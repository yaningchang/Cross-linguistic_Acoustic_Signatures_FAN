%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

Cross-linguistic Acoustic Signatures of Mild Cognitive Impairment in Speech

Please refer to our Frontiers' paper for the source code.

Created by Ya-Ning Chang, 29 Nov 2026

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

## Folder layout

| Path | Contents |
|------|-----------|
| `scripts/` | MLP training/eval, bootstrap, logistic baseline, Greek calibration, hierarchical SHAP |
| `preprocessing/preprocess_wav.py` | Demucs `htdemucs` vocal separation + 16 kHz peak normalisation |
| `result_presplit_all_examples_preprocessed_hidden256_per_dim/` | **Bundled for reproduction:** `extracted_features/` (train/test/Greek `.pth`) |
| `aggregate_outputs/` | CSV/JSON summaries from the paper (reference to compare new runs) |
| `requirements_reference.csv` | Python / library versions |

### Bundled results

| Subfolder | Contents |
|-----------|----------|
| `extracted_features/` | `zh_*`, `en_*`, `combined_*`, `gr_test.pth`, `normalisation_stats.pth` |

Scripts expect this tree in the **package root**. New analysis outputs (e.g. `results_ensemble_speaker/`, `greek_calibration/`) are written under the same tree when you run the steps below.

## WAVs

- **Original challenge WAVs** from TAUKADIAL and ADReSS-M need to be requested from their respective organisers under the corresponding data-access agreements.

## Typical workflow

Paths below assume your shell is at the **package root**.

```bash
# Optional) Audio → features from scratch (needs TAUKADIAL and ADReSS-M challenge WAVs + feature-extraction pipeline)
# python preprocessing/preprocess_wav.py --input path/to/recording.wav

# 1) Retrain all MLPs
python scripts/python run_seed.py

# 2) Speaker-level metrics
python scripts/eval_speaker_level_presplit.py

# 3) Bootstrap CIs
python scripts/bootstrap_speaker_metrics_presplit.py

# 4) Logistic baseline
python scripts/logistic_baseline_presplit.py

# 5) Greek scores + calibration tables
python scripts/dump_greek_scores.py
python scripts/analyse_greek_calibration.py
python scripts/greek_cv_youden_5fold.py

# 6) Hierarchical permutation SHAP
python scripts/run_two_stages_hierarchical_all_presplit.py
```
