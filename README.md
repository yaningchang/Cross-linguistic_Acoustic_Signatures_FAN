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
| `requirements_reference.csv` | Python / library versions (Supplementary Table S7-1) |

### Bundled results

| Subfolder | Contents |
|-----------|----------|
| `extracted_features/` | `zh_*`, `en_*`, `combined_*`, `gr_test.pth`, `normalisation_stats.pth` |

Scripts expect this tree in the **package root** (already present in the release zip). New analysis outputs (e.g. `results_ensemble_speaker/`, `greek_calibration/`) are written under the same tree when you run the steps below.

## What is outside the zip

- **Original challenge WAVs** (for Demucs preprocessing or regenerating features).

## Typical workflow

Paths below assume your shell is at the **package root**.

```bash
# Optional) Audio → features from scratch (needs TAUKADIAL and ADReSS-M challenge WAVs + feature-extraction pipeline)
# python preprocessing/preprocess_wav.py --input path/to/recording.wav

# 1) Retrain all MLPs (GPU; many hours)
# cd scripts && python run_seed.py && cd ..

# 2) Speaker-level Table 1 metrics (cwd = package root; uses bundled features + models)
export PYTHONPATH=scripts
python scripts/eval_speaker_level_presplit.py

# 3) Bootstrap CIs (Supplementary Note 3 / primary panels)
python scripts/bootstrap_speaker_metrics_presplit.py

# 4) Logistic baseline (Supplementary Note 5)
python scripts/logistic_baseline_presplit.py

# 5) Greek scores + calibration tables
python scripts/dump_greek_scores.py
python scripts/analyse_greek_calibration.py
python scripts/greek_cv_youden_5fold.py

# 6) Hierarchical permutation SHAP (optional, heavy)
python scripts/hierarchical_shap_presplit.py --help
cd scripts && python run_two_stages_hierarchical_all_presplit.py
```
