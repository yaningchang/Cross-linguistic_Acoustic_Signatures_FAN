#!/usr/bin/env python3
"""
Greek ADReSS-M: nested threshold selection for R2-3.

For each source model (primary configs), uses seed-averaged speaker probabilities
on Greek (from greek_calibration/seed_probs_{lang}.npy). Within each of
n_repeats random 5-fold splits (stratified by class):

  - On each fold, choose threshold on the union of the other four folds by
    maximising Youden's index J = sensitivity + specificity - 1 (equivalently UAR).
  - Classify the held-out fold at that threshold.
  - Pool held-out predictions across folds and compute UAR, sensitivity, specificity.

Reports mean ± SD across repeats (default 10).

Prerequisites:
  python dump_greek_scores.py   # writes seed_probs_*.npy and labels_*.npy

Usage:
  python greek_cv_youden_5fold.py
  python greek_cv_youden_5fold.py --n-repeats 10 --n-folds 5
"""
from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold

BASE = "result_presplit_all_examples_preprocessed_hidden256_per_dim"
CAL_DIR = os.path.join(BASE, "greek_calibration")
LANGS = ["en", "zh", "combined"]
PRIMARY = {"en": "time", "zh": "stft", "combined": "stft"}
TITLE = {
    "en": "English → Greek (TD)",
    "zh": "Chinese → Greek (STFT)",
    "combined": "Combined → Greek (STFT)",
}


def sens_spec_uar(y: np.ndarray, pred: np.ndarray) -> tuple[float, float, float]:
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    sens = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    return sens, spec, (sens + spec) / 2.0


def best_youden_threshold(y: np.ndarray, p: np.ndarray, grid: np.ndarray) -> float:
    best_t = 0.5
    best_j = -2.0
    for t in grid:
        pred = (p >= t).astype(int)
        sens, spec, _ = sens_spec_uar(y, pred)
        j = sens + spec - 1.0
        if j > best_j:
            best_j = j
            best_t = float(t)
    return best_t


def cv_youden_one_repeat(
    y: np.ndarray, p: np.ndarray, n_folds: int, split_seed: int, grid: np.ndarray
) -> dict:
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=split_seed)
    pooled_pred = np.full(len(y), -1, dtype=int)
    fold_thresholds = []

    for train_idx, test_idx in skf.split(np.zeros(len(y)), y):
        t_star = best_youden_threshold(y[train_idx], p[train_idx], grid)
        fold_thresholds.append(t_star)
        pooled_pred[test_idx] = (p[test_idx] >= t_star).astype(int)

    if (pooled_pred < 0).any():
        raise RuntimeError("Incomplete fold assignment in CV.")

    sens, spec, uar = sens_spec_uar(y, pooled_pred)
    f1 = float(f1_score(y, pooled_pred, zero_division=0))
    return {
        "sensitivity": sens,
        "specificity": spec,
        "uar": uar,
        "f1": f1,
        "threshold_mean": float(np.mean(fold_thresholds)),
        "threshold_sd": float(np.std(fold_thresholds, ddof=1))
        if len(fold_thresholds) > 1
        else 0.0,
        "fold_thresholds": fold_thresholds,
    }


def run(args):
    grid = np.linspace(args.grid_low, args.grid_high, args.grid_points)
    detail_rows = []
    summary_rows = []

    for lang in LANGS:
        prob_path = os.path.join(CAL_DIR, f"seed_probs_{lang}.npy")
        label_path = os.path.join(CAL_DIR, f"labels_{lang}.npy")
        if not os.path.isfile(prob_path):
            raise FileNotFoundError(
                f"{prob_path} missing — run dump_greek_scores.py first."
            )
        P = np.load(prob_path)  # [n_seeds, n_speakers]
        y = np.load(label_path).astype(int)
        p_mean = P.mean(axis=0)

        repeat_metrics = []
        for rep in range(args.n_repeats):
            seed = args.split_seed_base + rep
            m = cv_youden_one_repeat(y, p_mean, args.n_folds, seed, grid)
            repeat_metrics.append(m)
            detail_rows.append(
                {
                    "lang": lang,
                    "config": PRIMARY[lang],
                    "repeat": rep,
                    "split_seed": seed,
                    "n_speakers": len(y),
                    "n_patients": int(y.sum()),
                    "n_controls": int((y == 0).sum()),
                    **{k: m[k] for k in ("sensitivity", "specificity", "uar", "f1",
                                        "threshold_mean")},
                    "threshold_sd_fold": m["threshold_sd"],
                }
            )

        df_rep = pd.DataFrame(repeat_metrics)
        summary_rows.append(
            {
                "lang": lang,
                "config": PRIMARY[lang],
                "label": TITLE[lang],
                "n_repeats": args.n_repeats,
                "n_folds": args.n_folds,
                "probability": "seed_mean",
                "rule": "youden_on_train_folds",
                "uar_mean": df_rep.uar.mean(),
                "uar_sd": df_rep.uar.std(ddof=1),
                "sensitivity_mean": df_rep.sensitivity.mean(),
                "sensitivity_sd": df_rep.sensitivity.std(ddof=1),
                "specificity_mean": df_rep.specificity.mean(),
                "specificity_sd": df_rep.specificity.std(ddof=1),
                "f1_mean": df_rep.f1.mean(),
                "f1_sd": df_rep.f1.std(ddof=1),
                "threshold_mean_of_means": df_rep.threshold_mean.mean(),
            }
        )

    out_detail = os.path.join(CAL_DIR, args.out_detail)
    out_summary = os.path.join(CAL_DIR, args.out_summary)
    pd.DataFrame(detail_rows).to_csv(out_detail, index=False)
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(out_summary, index=False)

    print(f"\n=== Greek {args.n_folds}-fold CV, Youden threshold (n={args.n_repeats} repeats) ===\n")
    for _, r in summary.iterrows():
        print(
            f"{r['label']}:\n"
            f"  UAR  {r['uar_mean']:.3f} ± {r['uar_sd']:.3f}\n"
            f"  Sens {r['sensitivity_mean']:.3f} ± {r['sensitivity_sd']:.3f}\n"
            f"  Spec {r['specificity_mean']:.3f} ± {r['specificity_sd']:.3f}\n"
            f"  F1   {r['f1_mean']:.3f} ± {r['f1_sd']:.3f}\n"
        )
    print(f"[OK] {out_detail}\n[OK] {out_summary}")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--n-folds", type=int, default=5)
    p.add_argument("--n-repeats", type=int, default=10)
    p.add_argument("--split-seed-base", type=int, default=42)
    p.add_argument("--grid-low", type=float, default=0.01)
    p.add_argument("--grid-high", type=float, default=0.99)
    p.add_argument("--grid-points", type=int, default=197)
    p.add_argument("--out-detail", default="greek_cv_youden_5fold_detail.csv")
    p.add_argument("--out-summary", default="greek_cv_youden_5fold_summary.csv")
    return p.parse_args()


if __name__ == "__main__":
    run(parse_args())