#!/usr/bin/env python3
"""
bootstrap_speaker_metrics_presplit.py
=====================================
Speaker-level bootstrap confidence intervals on the TAUKADIAL held-out test set,
for the presplit manuscript pipeline (3-fold soft-vote ensemble per seed).

Unit of analysis
----------------
Speakers (not recordings): recording-level ensemble probabilities are averaged
within each speaker. Point estimates match Table 1: the mean of speaker-level
metrics across the ten random-seed soft-voting ensembles. Bootstrap confidence
intervals use stratified speaker resampling; each replicate averages the same
metrics across seeds on the resampled speakers.

Metrics at threshold 0.5 (default)
----------------------------------
F1, UAR, accuracy, ROC-AUC, PR-AUC (average precision), sensitivity (recall),
specificity, precision (PPV), NPV.

Also writes:
  - confusion matrix counts (TN, FP, FN, TP) at the point estimate
  - optional per-bootstrap confusion summaries in a long CSV

Usage
-----
  cd .../Frontiers/Data
  python bootstrap_speaker_metrics_presplit.py
  python bootstrap_speaker_metrics_presplit.py --configs time stft --n-bootstrap 5000
  python bootstrap_speaker_metrics_presplit.py --primary-only

Requires: torch, pandas, numpy, sklearn (same environment as cv_ensemble_presplit_v1).
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch.utils.data import DataLoader

from cv_ensemble_presplit_v1 import (
    DementiaFeatureDatasetCombo,
    collate_feats_labels,
    device,
    experiment_configs,
    predict_ensemble_logits,
)

SEEDS = [0, 1, 7, 42, 123, 555, 888, 999, 1337, 2024]
LANGS = ["zh", "en", "combined"]
PRIMARY_CONFIG = {"en": "time", "zh": "stft", "combined": "stft"}

ROOT = "result_presplit_all_examples_preprocessed_hidden256_per_dim"
FEATURE_DIR = os.path.join(ROOT, "extracted_features")
MODEL_DIR = os.path.join(ROOT, "models")
OUT_DIR = os.path.join(ROOT, "results_ensemble_speaker")

_SPK_RE = re.compile(r"(taukdial-\d+)", re.IGNORECASE)

METRIC_NAMES = [
    "f1",
    "uar",
    "accuracy",
    "roc_auc",
    "pr_auc",
    "sensitivity",
    "specificity",
    "precision",
    "npv",
]


def get_speaker_ids(test_dict) -> List[str]:
    spk = test_dict.get("speaker_ids")
    if spk is not None and len(spk) == len(test_dict["labels"]):
        return [str(s) for s in spk]
    paths = test_dict.get("paths")
    if paths is None:
        raise KeyError("Test .pth has neither 'speaker_ids' nor 'paths'.")
    ids = []
    for p in paths:
        name = os.path.basename(str(p))
        m = _SPK_RE.match(name)
        ids.append(m.group(1) if m else re.sub(r"-\d+\.\w+$", "", name))
    return ids


def recording_to_speaker_probs(
    speaker_ids: List[str], probs: np.ndarray, labels: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """Mean recording probability per speaker; one label per speaker."""
    df = pd.DataFrame({"spk": speaker_ids, "p": probs, "y": labels})
    if df.groupby("spk")["y"].nunique().max() > 1:
        raise ValueError("Inconsistent labels within a speaker.")
    spk = (
        df.groupby("spk", sort=True)
        .agg(p=("p", "mean"), y=("y", "first"))
        .reset_index()
    )
    return (
        spk["p"].values.astype(float),
        spk["y"].values.astype(int),
        spk["spk"].tolist(),
    )


def metrics_from_speaker_vectors(
    y: np.ndarray, p: np.ndarray, threshold: float
) -> Dict[str, float]:
    pred = (p >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    sens = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    npv = tn / (tn + fn) if (tn + fn) > 0 else float("nan")
    uar = (sens + spec) / 2.0
    roc = roc_auc_score(y, p) if len(np.unique(y)) > 1 else float("nan")
    pr = average_precision_score(y, p) if len(np.unique(y)) > 1 else float("nan")
    return {
        "f1": float(f1_score(y, pred, zero_division=0)),
        "uar": float(uar),
        "accuracy": float(accuracy_score(y, pred)),
        "roc_auc": float(roc),
        "pr_auc": float(pr),
        "sensitivity": float(sens),
        "specificity": float(spec),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "npv": float(npv),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def predict_speaker_probs_one_seed(
    lang: str, cfg: dict, seed: int, test_dict
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    speaker_ids = get_speaker_ids(test_dict)
    pattern = os.path.join(MODEL_DIR, f"model_{lang}_{cfg['name']}_s{seed}_f[0-9].pth")
    paths = sorted(glob.glob(pattern))
    if not paths:
        raise FileNotFoundError(pattern)
    ckpts = [torch.load(p, map_location=device, weights_only=False) for p in paths]
    input_dim = ckpts[0]["input_dim"]
    fold_models = [(i, c["state_dict"]) for i, c in enumerate(ckpts)]
    ds = DementiaFeatureDatasetCombo(
        test_dict["time"],
        test_dict["egemaps"],
        test_dict["stft"],
        test_dict["labels"],
        **{k: cfg[k] for k in ["use_time", "use_ege", "use_stft"]},
    )
    loader = DataLoader(
        ds, batch_size=8, shuffle=False, collate_fn=collate_feats_labels
    )
    logits, labels = predict_ensemble_logits(fold_models, input_dim, loader)
    probs = torch.sigmoid(logits).numpy()
    y = labels.numpy().astype(int)
    return recording_to_speaker_probs(speaker_ids, probs, y)


def collect_cross_seed_speaker_table(
    lang: str, cfg_name: str, seeds: List[int], test_dict
) -> pd.DataFrame:
    cfg = next(c for c in experiment_configs if c["name"] == cfg_name)
    tables = []
    for seed in seeds:
        p, y, spk = predict_speaker_probs_one_seed(lang, cfg, seed, test_dict)
        tables.append(pd.DataFrame({"speaker_id": spk, "y": y, f"p_s{seed}": p}))
    out = tables[0]
    for t in tables[1:]:
        out = out.merge(t, on=["speaker_id", "y"], how="inner")
    prob_cols = [c for c in out.columns if c.startswith("p_s")]
    out["p_mean"] = out[prob_cols].mean(axis=1)
    return out


def stratified_speaker_bootstrap_indices(
    y: np.ndarray, rng: np.random.Generator
) -> np.ndarray:
    """Sample speakers with replacement, stratified by class (same n per class)."""
    idx = np.arange(len(y))
    draws = []
    for cls in (0, 1):
        pool = idx[y == cls]
        if len(pool) == 0:
            raise ValueError(f"No speakers in class {cls}")
        draws.append(rng.choice(pool, size=len(pool), replace=True))
    return np.concatenate(draws)


def mean_metric_across_seeds(
    y: np.ndarray, p_by_seed: np.ndarray, threshold: float
) -> Dict[str, float]:
    """Mean of per-seed speaker metrics (same summary as Table 1)."""
    per_seed = [
        metrics_from_speaker_vectors(y, p_by_seed[s], threshold)
        for s in range(p_by_seed.shape[0])
    ]
    point = {}
    for m in METRIC_NAMES:
        if m == "npv":
            defined = [row["npv"] for row in per_seed if not np.isnan(row["npv"])]
            point[m] = float(np.mean(defined)) if defined else float("nan")
            point["npv_n_defined_seeds"] = len(defined)
        else:
            point[m] = float(np.mean([row[m] for row in per_seed]))
    for k in ("tn", "fp", "fn", "tp"):
        mean_k = float(np.mean([row[k] for row in per_seed]))
        point[f"{k}_frac"] = mean_k
        point[k] = int(round(mean_k))
    return point


def bootstrap_metrics_pooled_prob(
    y: np.ndarray,
    p: np.ndarray,
    threshold: float,
    n_boot: int,
    ci: float,
    rng: np.random.Generator,
    stratified: bool,
) -> Tuple[Dict[str, float], Dict[str, Tuple[float, float]], List[Dict[str, float]]]:
    """Legacy: single metric vector from seed-averaged probabilities."""
    point = metrics_from_speaker_vectors(y, p, threshold)
    rows = []
    for _ in range(n_boot):
        if stratified:
            b_idx = stratified_speaker_bootstrap_indices(y, rng)
        else:
            b_idx = rng.choice(len(y), size=len(y), replace=True)
        rows.append(metrics_from_speaker_vectors(y[b_idx], p[b_idx], threshold))
    boot_df = pd.DataFrame(rows)
    alpha = (1.0 - ci) / 2.0
    lo, hi = alpha, 1.0 - alpha
    intervals = {}
    for m in METRIC_NAMES:
        if m not in boot_df.columns:
            continue
        series = boot_df[m].dropna()
        if series.empty:
            intervals[m] = (float("nan"), float("nan"))
        else:
            intervals[m] = (
                float(np.nanpercentile(series, 100 * lo)),
                float(np.nanpercentile(series, 100 * hi)),
            )
    return point, intervals, rows


def bootstrap_metrics_table1(
    y: np.ndarray,
    p_by_seed: np.ndarray,
    threshold: float,
    n_boot: int,
    ci: float,
    rng: np.random.Generator,
    stratified: bool,
) -> Tuple[Dict[str, float], Dict[str, Tuple[float, float]], List[Dict[str, float]]]:
    """Point = mean across seeds; CI from speaker bootstrap of that mean."""
    point = mean_metric_across_seeds(y, p_by_seed, threshold)
    rows = []
    n = len(y)
    for _ in range(n_boot):
        if stratified:
            b_idx = stratified_speaker_bootstrap_indices(y, rng)
        else:
            b_idx = rng.choice(n, size=n, replace=True)
        rows.append(mean_metric_across_seeds(y[b_idx], p_by_seed[:, b_idx], threshold))
    boot_df = pd.DataFrame(rows)
    alpha = (1.0 - ci) / 2.0
    lo, hi = alpha, 1.0 - alpha
    intervals = {}
    for m in METRIC_NAMES:
        if m not in boot_df.columns:
            continue
        series = boot_df[m].dropna()
        if series.empty:
            intervals[m] = (float("nan"), float("nan"))
        else:
            intervals[m] = (
                float(np.nanpercentile(series, 100 * lo)),
                float(np.nanpercentile(series, 100 * hi)),
            )
    return point, intervals, rows


def probabilities_by_seed_matrix(spk_table: pd.DataFrame, seeds: List[int]) -> np.ndarray:
    cols = []
    for s in seeds:
        col = f"p_s{s}"
        if col not in spk_table.columns:
            raise ValueError(f"Missing column {col} in speaker table")
        cols.append(spk_table[col].values.astype(float))
    return np.stack(cols, axis=0)


def run(args):
    os.makedirs(OUT_DIR, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    if args.primary_only:
        configs = [PRIMARY_CONFIG[l] for l in args.langs]
        lang_cfg_pairs = list(zip(args.langs, configs))
    else:
        names = args.configs if args.configs else [c["name"] for c in experiment_configs]
        lang_cfg_pairs = [(lang, cn) for lang in args.langs for cn in names]

    ci_rows = []
    cm_rows = []
    boot_long = []

    seeds = SEEDS if args.seeds == "all" else [int(x) for x in args.seeds.split(",")]

    for lang, cfg_name in lang_cfg_pairs:
        test_pth = os.path.join(FEATURE_DIR, f"{lang}_test.pth")
        if not os.path.exists(test_pth):
            print(f"[SKIP] missing {test_pth}")
            continue
        test_dict = torch.load(test_pth, map_location="cpu", weights_only=False)
        print(f"[INFO] {lang} / {cfg_name} — loading {len(seeds)} seeds…")
        try:
            spk_table = collect_cross_seed_speaker_table(
                lang, cfg_name, seeds, test_dict
            )
        except FileNotFoundError as e:
            print(f"[SKIP] {lang}/{cfg_name}: {e}")
            continue

        y = spk_table["y"].values.astype(int)
        p_by_seed = probabilities_by_seed_matrix(spk_table, seeds)
        estimand = args.point_estimand

        if estimand == "table1_mean_seeds":
            point, intervals, boot_rows = bootstrap_metrics_table1(
                y,
                p_by_seed,
                args.threshold,
                args.n_bootstrap,
                args.ci,
                rng,
                stratified=not args.unstratified,
            )
            probability_note = "table1_mean_seeds"
        elif estimand == "pooled_probabilities":
            p = spk_table["p_mean"].values.astype(float)
            point, intervals, boot_rows = bootstrap_metrics_pooled_prob(
                y,
                p,
                args.threshold,
                args.n_bootstrap,
                args.ci,
                rng,
                stratified=not args.unstratified,
            )
            probability_note = "mean_seeds"
        else:
            seed_int = int(estimand)
            col = f"p_s{seed_int}"
            if col not in spk_table.columns:
                raise ValueError(f"Missing column {col}")
            p = spk_table[col].values.astype(float)
            point, intervals, boot_rows = bootstrap_metrics_pooled_prob(
                y,
                p,
                args.threshold,
                args.n_bootstrap,
                args.ci,
                rng,
                stratified=not args.unstratified,
            )
            probability_note = str(seed_int)

        for m in METRIC_NAMES:
            lo, hi = intervals.get(m, (float("nan"), float("nan")))
            ci_rows.append(
                {
                    "lang": lang,
                    "config": cfg_name,
                    "n_speakers": len(y),
                    "n_patients": int((y == 1).sum()),
                    "n_controls": int((y == 0).sum()),
                    "n_seeds_pooled": len(seeds),
                    "threshold": args.threshold,
                    "probability": probability_note,
                    "point_estimand": estimand,
                    "bootstrap_reps": args.n_bootstrap,
                    "ci_level": args.ci,
                    "metric": m,
                    "point_estimate": point[m],
                    "ci_low": lo,
                    "ci_high": hi,
                }
            )

        n_pat = int((y == 1).sum())
        n_ctl = int((y == 0).sum())
        cm_rows.append(
            {
                "lang": lang,
                "config": cfg_name,
                "threshold": args.threshold,
                "tn": point["tn"],
                "fp": point["fp"],
                "fn": point["fn"],
                "tp": point["tp"],
                "tn_mean": point["tn_frac"],
                "fp_mean": point["fp_frac"],
                "fn_mean": point["fn_frac"],
                "tp_mean": point["tp_frac"],
                "n_speakers": len(y),
                "n_patients": n_pat,
                "n_controls": n_ctl,
            }
        )

        if args.save_bootstrap_distribution:
            for i, row in enumerate(boot_rows):
                boot_long.append(
                    {"lang": lang, "config": cfg_name, "rep": i, **{k: row[k] for k in METRIC_NAMES}}
                )

        print(
            f"  {lang}/{cfg_name} n={len(y)} | F1 {point['f1']:.3f} "
            f"[{intervals['f1'][0]:.3f}, {intervals['f1'][1]:.3f}] | "
            f"UAR {point['uar']:.3f} [{intervals['uar'][0]:.3f}, {intervals['uar'][1]:.3f}]"
        )

    ci_path = os.path.join(OUT_DIR, args.out_ci)
    cm_path = os.path.join(OUT_DIR, args.out_cm)
    pd.DataFrame(ci_rows).to_csv(ci_path, index=False)
    pd.DataFrame(cm_rows).to_csv(cm_path, index=False)

    meta = {
        "description": "Speaker-level bootstrap on TAUKADIAL held-out test",
        "stratified_bootstrap": not args.unstratified,
        "point_estimand": args.point_estimand,
        "seeds": seeds,
        "primary_config_map": PRIMARY_CONFIG,
    }
    with open(os.path.join(OUT_DIR, args.out_meta), "w") as f:
        json.dump(meta, f, indent=2)

    if args.save_bootstrap_distribution and boot_long:
        pd.DataFrame(boot_long).to_csv(
            os.path.join(OUT_DIR, args.out_boot_long), index=False
        )

    # Wide summary for supplementary table (one row per lang/config)
    wide = []
    for (lang, cfg), g in pd.DataFrame(ci_rows).groupby(["lang", "config"]):
        row = {"lang": lang, "config": cfg}
        for _, r in g.iterrows():
            m = r["metric"]
            row[f"{m}_point"] = r["point_estimate"]
            row[f"{m}_ci_low"] = r["ci_low"]
            row[f"{m}_ci_high"] = r["ci_high"]
        wide.append(row)
    wide_path = os.path.join(OUT_DIR, args.out_wide)
    pd.DataFrame(wide).to_csv(wide_path, index=False)

    print(f"\n[FINISH]\n  {ci_path}\n  {cm_path}\n  {wide_path}")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--langs",
        nargs="+",
        default=LANGS,
        choices=LANGS,
        help="Language conditions (default: all)",
    )
    p.add_argument(
        "--configs",
        nargs="*",
        default=None,
        help="Feature configs (default: all seven)",
    )
    p.add_argument(
        "--primary-only",
        action="store_true",
        help="Only en=time, zh=stft, combined=stft (Table 1 bold configs)",
    )
    p.add_argument("--n-bootstrap", type=int, default=2000)
    p.add_argument("--ci", type=float, default=0.95)
    p.add_argument("--threshold", type=float, default=0.5)
    p.add_argument(
        "--point-estimand",
        default="table1_mean_seeds",
        choices=("table1_mean_seeds", "pooled_probabilities"),
        help="Point estimate: table1_mean_seeds (default, matches Table 1) or "
        "pooled_probabilities (seed-averaged probs, legacy)",
    )
    p.add_argument(
        "--seeds",
        default="all",
        help="'all' or comma-separated list matching training seeds",
    )
    p.add_argument(
        "--unstratified",
        action="store_true",
        help="Use simple bootstrap instead of stratified by class",
    )
    p.add_argument("--seed", type=int, default=42, help="RNG seed for bootstrap")
    p.add_argument("--save-bootstrap-distribution", action="store_true")
    p.add_argument("--out-ci", default="bootstrap_ci_speaker_level.csv")
    p.add_argument("--out-cm", default="confusion_matrix_speaker_level.csv")
    p.add_argument("--out-wide", default="bootstrap_ci_speaker_level_wide.csv")
    p.add_argument("--out-boot-long", default="bootstrap_metric_replicates.csv")
    p.add_argument("--out-meta", default="bootstrap_run_meta.json")
    return p.parse_args()


if __name__ == "__main__":
    run(parse_args())