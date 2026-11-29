#!/usr/bin/env python3
"""
L2 logistic regression baseline mirroring the presplit MLP pipeline (R2-3).

Matches:
  - StratifiedGroupKFold by speaker (default 3 folds, same seeds as MLP)
  - Soft-vote ensemble: mean predicted P(patient) across fold models
  - Decision threshold 0.5 at speaker level (mean recording probability)
  - Seven feature configurations, zh / en / combined

Regularisation: sklearn LogisticRegression with fixed C (default 1.0), penalty L2,
class_weight='balanced' (analogous to WeightedRandomSampler on the MLP).

Outputs: results_logistic_baseline/
  detailed_speaker_results.csv
  speaker_level_summary.csv
  greek_speaker_results.csv  (zero-shot, renormalised as eval_ensemble_greek_renorm)

Usage:
  cd .../Frontiers/Data
  python logistic_baseline_presplit.py
  python logistic_baseline_presplit.py --c 1.0 --cv-folds 3
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import re
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold

from cv_ensemble_presplit_v1 import (
    DementiaFeatureDatasetCombo,
    experiment_configs,
)

SEEDS = [0, 1, 7, 42, 123, 555, 888, 999, 1337, 2024]
LANGS = ["zh", "en", "combined"]
ROOT = "result_presplit_all_examples_preprocessed_hidden256_per_dim"
FEATURE_DIR = os.path.join(ROOT, "extracted_features")
OUT_DIR = os.path.join(ROOT, "results_logistic_baseline")
STATS_PATH = os.path.join(FEATURE_DIR, "normalisation_stats.pth")

_SPK_RE = re.compile(r"(taukdial-\d+)", re.IGNORECASE)


def get_speaker_ids(d: dict) -> List[str]:
    spk = d.get("speaker_ids")
    if spk is not None and len(spk) == len(d["labels"]):
        return [str(s) for s in spk]
    paths = d["paths"]
    ids = []
    for p in paths:
        name = os.path.basename(str(p))
        m = _SPK_RE.match(name)
        ids.append(m.group(1) if m else re.sub(r"-\d+\.\w+$", "", name))
    return ids


def feature_matrix(data_dict: dict, config: dict) -> np.ndarray:
    """Recording-level design matrix (same concatenation as MLP dataset)."""
    ds = DementiaFeatureDatasetCombo(
        data_dict["time"],
        data_dict["egemaps"],
        data_dict["stft"],
        data_dict["labels"],
        **{k: config[k] for k in ["use_time", "use_ege", "use_stft"]},
    )
    rows = []
    for i in range(len(ds)):
        feat, _ = ds[i]
        if feat.dim() == 3:
            feat = feat.mean(dim=0)
        rows.append(feat.numpy().ravel())
    return np.stack(rows)


def train_fold_models(
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    seed: int,
    cv_folds: int,
    C: float,
) -> List[LogisticRegression]:
    sgkf = StratifiedGroupKFold(n_splits=cv_folds, shuffle=True, random_state=seed)
    models = []
    for tr_idx, va_idx in sgkf.split(np.zeros(len(y)), y, groups=groups):
        if set(groups[tr_idx]).intersection(set(groups[va_idx])):
            raise RuntimeError("Speaker leakage between train and val fold.")
        clf = LogisticRegression(
            C=C,
            penalty="l2",
            solver="lbfgs",
            max_iter=5000,
            class_weight="balanced",
            random_state=seed,
        )
        clf.fit(X[tr_idx], y[tr_idx])
        models.append(clf)
    return models


def ensemble_probs(models: List[LogisticRegression], X: np.ndarray) -> np.ndarray:
    preds = np.stack([m.predict_proba(X)[:, 1] for m in models], axis=0)
    return preds.mean(axis=0)


def speaker_aggregate(
    speaker_ids: List[str], probs: np.ndarray, labels: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    df = pd.DataFrame({"spk": speaker_ids, "p": probs, "y": labels})
    g = df.groupby("spk", sort=True).agg(p=("p", "mean"), y=("y", "first")).reset_index()
    return g["p"].values.astype(float), g["y"].values.astype(int)


def speaker_metrics(y: np.ndarray, p: np.ndarray, threshold: float = 0.5) -> dict:
    pred = (p >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    sens = tp / (tp + fn) if (tp + fn) else 0.0
    spec = tn / (tn + fp) if (tn + fp) else 0.0
    npv = tn / (tn + fn) if (tn + fn) > 0 else float("nan")
    return {
        "n_speakers": len(y),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "uar": float((sens + spec) / 2),
        "acc": float((pred == y).mean()),
        "auc": float(roc_auc_score(y, p)) if len(set(y)) > 1 else float("nan"),
        "ap": float(average_precision_score(y, p)) if len(set(y)) > 1 else float("nan"),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(sens),
        "specificity": float(spec),
        "npv": float(npv),
    }


def weighted_avg_stats(stats_a, stats_b, n_a, n_b):
    out = {}
    w_a, w_b = n_a / (n_a + n_b), n_b / (n_a + n_b)
    for feat in stats_a:
        if feat not in stats_b:
            continue
        mu_a, sd_a = stats_a[feat]
        mu_b, sd_b = stats_b[feat]
        mu = w_a * mu_a + w_b * mu_b
        var = (
            w_a * sd_a**2
            + w_b * sd_b**2
            + w_a * (mu_a - mu) ** 2
            + w_b * (mu_b - mu) ** 2
        )
        out[feat] = (mu, torch.sqrt(var))
    return out


def renormalise_gr(gr_data, from_stats, to_stats):
    out = copy.deepcopy(gr_data)
    for feat in ["time", "egemaps", "stft"]:
        if feat not in from_stats or feat not in to_stats or not out.get(feat):
            continue
        mu_from, sd_from = from_stats[feat]
        mu_to, sd_to = to_stats[feat]
        out[feat] = [
            ((t.float() * sd_from + mu_from) - mu_to) / (sd_to + 1e-12) for t in out[feat]
        ]
    return out


def greek_target_stats():
    norm = torch.load(STATS_PATH, map_location="cpu", weights_only=False)
    n_zh = len(
        torch.load(os.path.join(FEATURE_DIR, "zh_train.pth"), map_location="cpu", weights_only=False)[
            "labels"
        ]
    )
    n_en = len(
        torch.load(os.path.join(FEATURE_DIR, "en_train.pth"), map_location="cpu", weights_only=False)[
            "labels"
        ]
    )
    combined = weighted_avg_stats(norm["ZH"], norm["EN"], n_zh, n_en)
    return norm["GR"], {"zh": norm["ZH"], "en": norm["EN"], "combined": combined}


def run(args):
    os.makedirs(OUT_DIR, exist_ok=True)
    tauk_rows = []
    greek_rows = []
    fold_models_cache: Dict[Tuple[str, str, int], List] = {}

    for seed in args.seeds:
        for lang in args.langs:
            train_pth = os.path.join(FEATURE_DIR, f"{lang}_train.pth")
            test_pth = os.path.join(FEATURE_DIR, f"{lang}_test.pth")
            train = torch.load(train_pth, map_location="cpu", weights_only=False)
            test = torch.load(test_pth, map_location="cpu", weights_only=False)
            y_tr = np.array(train["labels"], dtype=int)
            g_tr = np.array(get_speaker_ids(train))
            spk_te = get_speaker_ids(test)
            y_te = np.array(test["labels"], dtype=int)

            for cfg in experiment_configs:
                if args.configs is not None and cfg["name"] not in args.configs:
                    continue
                X_tr = feature_matrix(train, cfg)
                X_te = feature_matrix(test, cfg)
                models = train_fold_models(
                    X_tr, y_tr, g_tr, seed, args.cv_folds, args.c
                )
                fold_models_cache[(lang, cfg["name"], seed)] = models
                p_rec = ensemble_probs(models, X_te)
                p_spk, y_spk = speaker_aggregate(spk_te, p_rec, y_te)
                m = speaker_metrics(y_spk, p_spk, args.threshold)
                tauk_rows.append(
                    {
                        "seed": seed,
                        "lang": lang,
                        "experiment": cfg["name"],
                        "folds": len(models),
                        **m,
                    }
                )
                print(
                    f"seed {seed:4d} | {lang:8s} | {cfg['name']:10s} | "
                    f"F1={m['f1']:.3f} UAR={m['uar']:.3f} AUC={m['auc']:.3f}"
                )

    gr_raw = torch.load(os.path.join(FEATURE_DIR, "gr_test.pth"), map_location="cpu", weights_only=False)
    gr_from, gr_targets = greek_target_stats()
    primary = {"en": "time", "zh": "stft", "combined": "stft"}

    for seed in args.seeds:
        for lang in ["en", "zh", "combined"]:
            cfg_name = primary[lang]
            key = (lang, cfg_name, seed)
            if key not in fold_models_cache:
                continue
            cfg = next(c for c in experiment_configs if c["name"] == cfg_name)
            test_gr = renormalise_gr(gr_raw, gr_from, gr_targets[lang])
            X_gr = feature_matrix(test_gr, cfg)
            p_rec = ensemble_probs(fold_models_cache[key], X_gr)
            spk = get_speaker_ids(test_gr)
            p_spk, y_spk = speaker_aggregate(spk, p_rec, np.array(test_gr["labels"], dtype=int))
            m = speaker_metrics(y_spk, p_spk, args.threshold)
            greek_rows.append(
                {"seed": seed, "lang": lang, "experiment": cfg_name, **m}
            )

    df = pd.DataFrame(tauk_rows)
    df.to_csv(os.path.join(OUT_DIR, "detailed_speaker_results.csv"), index=False)

    summary = (
        df.groupby(["lang", "experiment"])[["f1", "uar", "acc", "auc"]]
        .agg(["mean", "std"])
        .reset_index()
    )
    summary.columns = [
        "lang",
        "experiment",
        "F1_mean",
        "F1_std",
        "UAR_mean",
        "UAR_std",
        "ACC_mean",
        "ACC_std",
        "AUC_mean",
        "AUC_std",
    ]
    summary.to_csv(os.path.join(OUT_DIR, "speaker_level_summary.csv"), index=False)

    if greek_rows:
        pd.DataFrame(greek_rows).to_csv(
            os.path.join(OUT_DIR, "greek_speaker_results.csv"), index=False
        )

    meta = {
        "model": "LogisticRegression",
        "penalty": "l2",
        "C": args.c,
        "class_weight": "balanced",
        "cv_folds": args.cv_folds,
        "threshold": args.threshold,
        "seeds": list(args.seeds),
        "speaker_level_aggregation": "mean_recording_probability",
        "ensemble": "mean_fold_probabilities",
    }
    with open(os.path.join(OUT_DIR, "logistic_baseline_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)

    print("\n=== Logistic baseline (speaker-level mean ± SD) — primary configs ===")
    for lang, cfg in primary.items():
        sub = df[(df.lang == lang) & (df.experiment == cfg)]
        if sub.empty:
            continue
        print(
            f"{lang}/{cfg}: F1 {sub.f1.mean():.3f}±{sub.f1.std():.3f} | "
            f"UAR {sub.uar.mean():.3f}±{sub.uar.std():.3f}"
        )
    print(f"\n[FINISH] {OUT_DIR}")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--c", type=float, default=1.0, help="Fixed L2 inverse penalty (a priori)")
    p.add_argument("--cv-folds", type=int, default=3)
    p.add_argument("--threshold", type=float, default=0.5)
    p.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    p.add_argument("--langs", nargs="+", default=LANGS)
    p.add_argument("--configs", nargs="*", default=None, help="Subset of config names (default all)")
    return p.parse_args()


if __name__ == "__main__":
    run(parse_args())