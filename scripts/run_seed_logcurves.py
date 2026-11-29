import os
import sys
import subprocess

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PKG_ROOT = os.path.dirname(SCRIPT_DIR)
TRAINER = os.path.join(SCRIPT_DIR, "cv_ensemble_presplit_v1_logcurves.py")
ANALYSIS_DIR = os.path.join(PKG_ROOT, "result_presplit_all_examples_preprocessed_hidden256_per_dim")
FEATURE_DIR = os.path.join(ANALYSIS_DIR, "extracted_features")

# Same 10 seeds as the original run_seed.py so training is reproduced exactly.
seeds = [42, 123, 999, 7, 2024, 888, 1, 555, 1337, 0]
languages = ['en', 'zh', 'combined']


def stage_1_training_logcurves():
    """Re-run training with the logging-enabled trainer to capture per-epoch
    learning curves and early-stopping epochs. Does NOT overwrite the existing
    models/ or results/ (curves go to curves/, metrics to results_logcheck/)."""
    for seed in seeds:
        print(f"\n>>> LOGCURVES training: Seed {seed} <<<")
        cmd = [
            sys.executable, TRAINER,
            "--run_experiments",
            "--seed", str(seed),
            "--cv_folds", "3",
            "--save_feature_dir", FEATURE_DIR,
            "--analysis_dir", ANALYSIS_DIR,
        ]
        subprocess.run(cmd, check=True, cwd=SCRIPT_DIR)


if __name__ == "__main__":
    stage_1_training_logcurves()
