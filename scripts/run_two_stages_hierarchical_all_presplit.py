"""Batch runner: hierarchical Permutation SHAP for all language × seed × fold (config=all)."""
import os
import subprocess
import sys
from pathlib import Path

RESULT_ROOT = "../result_presplit_all_examples_preprocessed_hidden256_per_dim"
TARGET_CONFIG = "all"
LANGUAGES = ("zh", "en", "combined")
SEEDS = (42, 123, 999, 7, 2024, 888, 1, 555, 1337, 0)
FOLDS = range(3)

SCRIPT_DIR = Path(__file__).resolve().parent
HIERARCHICAL_SHAP = SCRIPT_DIR / "hierarchical_shap_presplit.py"


def run_all_config_hierarchical():
    analysis_dir = os.path.abspath(os.path.join(SCRIPT_DIR, RESULT_ROOT))
    models_dir = os.path.join(analysis_dir, "models")
    feature_dir = os.path.join(analysis_dir, "extracted_features")
    output_base = os.path.join(analysis_dir, "hierarchical_results_all_config")

    print(f"[INFO] Cross-language hierarchical SHAP (config={TARGET_CONFIG})...")

    for lang in LANGUAGES:
        for seed in SEEDS:
            for fold in FOLDS:
                model_name = f"model_{lang}_{TARGET_CONFIG}_s{seed}_f{fold}.pth"
                model_path = os.path.join(models_dir, model_name)
                if not os.path.exists(model_path):
                    print(f"[SKIP] Missing checkpoint: {model_path}")
                    continue

                output_dir = os.path.join(
                    output_base, f"{lang}_{TARGET_CONFIG}_s{seed}_f{fold}"
                )
                os.makedirs(output_dir, exist_ok=True)

                print(
                    f"[RUN] {lang.upper()} seed={seed} fold={fold} config={TARGET_CONFIG}"
                )

                cmd = [
                    sys.executable,
                    str(HIERARCHICAL_SHAP),
                    "--model",
                    model_path,
                    "--scenario",
                    lang,
                    "--config",
                    TARGET_CONFIG,
                    "--feature_dir",
                    feature_dir,
                    "--output_dir",
                    output_dir,
                    "--top_k_groups",
                    "6",
                    "--n_perms_s1",
                    "100",
                    "--n_perms_s2",
                    "40",
                    "--seed",
                    str(seed),
                    "--split",
                    "train_bg",
                    "--save_samples",
                ]
                try:
                    subprocess.run(cmd, check=True, cwd=SCRIPT_DIR)
                except subprocess.CalledProcessError as exc:
                    print(f"[ERROR] Failed on {model_name}: {exc}")

    print(f"\n[DONE] Outputs under: {output_base}")


if __name__ == "__main__":
    run_all_config_hierarchical()