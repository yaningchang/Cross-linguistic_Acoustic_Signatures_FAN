"""Train all MLP seeds for the presplit manuscript (7 configs × 3 languages).

After this finishes, run eval_speaker_level_presplit.py for held-out speaker-level
metrics (Table 1).
"""
import subprocess

SEEDS = [42, 123, 999, 7, 2024, 888, 1, 555, 1337, 0]

RESULT_ROOT = "../result_presplit_all_examples_preprocessed_hidden256_per_dim"
FEATURE_DIR = f"{RESULT_ROOT}/extracted_features"


def train_all_seeds():
    for seed in SEEDS:
        print(f"\n>>> Training all configs (en, zh, combined), seed {seed} <<<")
        cmd = [
            "python",
            "cv_ensemble_presplit_v1.py",
            "--run_experiments",
            "--seed",
            str(seed),
            "--cv_folds",
            "3",
            "--save_feature_dir",
            FEATURE_DIR,
            "--analysis_dir",
            RESULT_ROOT,
        ]
        subprocess.run(cmd, check=True)


if __name__ == "__main__":
    train_all_seeds()