#!/usr/bin/env python3
"""
Speaker-level bootstrap CIs for the three primary configurations on:
  Panel A — TAUKADIAL held-out test set
  Panel B — Greek ADReSS-M zero-shot transfer (renormalised features)

Point estimates match Table 1 / Greek tables: mean of per-seed speaker-level
metrics. Greek uses one recording per speaker (no recording aggregation).

Outputs under results_ensemble_speaker/:
  bootstrap_primary_panels_long.csv
  bootstrap_primary_panels_wide.csv

Usage (from Frontiers/Data):
  python bootstrap_primary_tauk_greek.py
  python bootstrap_primary_tauk_greek.py --n-bootstrap 2000
"""
from __future__ import annotations

import argparse
import copy
import glob
import json
import os
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from bootstrap_speaker_metrics_presplit import (
    METRIC_NAMES,
    SEEDS,
    bootstrap_metrics_table1,
    collect_cross_seed_speaker_table,
    get_speaker_ids,
    probabilities_by_seed_matrix,
    recording_to_speaker_probs,
)
from cv_ensemble_presplit_v1 import (
    DementiaFeatureDatasetCombo,
    collate_feats_labels,
    device,
    experiment_configs,
    predict_ensemble_logits,
)

ROOT = "result_presplit_all_examples_preprocessed_hidden256_per_dim"
FEATURE_DIR = os.path.join(ROOT, "extracted_features")
MODEL_DIR = os.path.join(ROOT, "models")
OUT_DIR = os.path.join(ROOT, "results_ensemble_speaker")
STATS_PATH = os.path.join(FEATURE_DIR, "normalisation_stats.pth")

PRIMARY = {"en": "time", "zh": "stft", "combined": "stft"}


def _weighted_avg_stats(stats_a, stats_b, n_a, n_b):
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


def greek_target_stats():
    norm_stats = torch.load(STATS_PATH, map_location="cpu", weights_only=False)
    n_zh = len(
        torch.load(
            os.path.join(FEATURE_DIR, "zh_train.pth"), map_location="cpu", weights_only=False
        )["labels"]
    )
    n_en = len(
        torch.load(
            os.path.join(FEATURE_DIR, "en_train.pth"), map_location="cpu", weights_only=False
        )["labels"]
    )
    combined = _weighted_avg_stats(norm_stats["ZH"], norm_stats["EN"], n_zh, n_en)
    return norm_stats["GR"], {
        "zh": norm_stats["ZH"],
        "en": norm_stats["EN"],
        "combined": combined,
    }


def renormalise_gr_test(gr_data, from_stats, to_stats):
    out = copy.deepcopy(gr_data)
    for feat in ["time", "egemaps", "stft"]:
        if feat not in from_stats or feat not in to_stats:
            continue
        if not out.get(feat):
            continue
        mu_from, sd_from = from_stats[feat]
        mu_to, sd_to = to_stats[feat]
        out[feat] = [
            ((t.float() * sd_from + mu_from) - mu_to) / (sd_to + 1e-12) for t in out[feat]
        ]
    return out


def collect_greek_cross_seed_table(
    lang: str, cfg_name: str, seeds: List[int], test_dict
) -> pd.DataFrame:
    cfg = next(c for c in experiment_configs if c["name"] == cfg_name)
    speaker_ids = get_speaker_ids(test_dict)
    tables = []
    for seed in seeds:
        pattern = os.path.join(MODEL_DIR, f"model_{lang}_{cfg['name']}_s{seed}_f[0-9].pth")
        paths = sorted(glob.glob(pattern))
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
        loader = DataLoader(ds, batch_size=8, shuffle=False, collate_fn=collate_feats_labels)
        logits, labels = predict_ensemble_logits(fold_models, input_dim, loader)
        probs = torch.sigmoid(logits).numpy()
        y = labels.numpy().astype(int)
        p, y_spk, spk = recording_to_speaker_probs(speaker_ids, probs, y)
        tables.append(
            pd.DataFrame(
                {
                    "speaker_id": spk,
                    "y": y_spk,
                    f"p_s{seed}": p,
                }
            )
        )
    out = tables[0]
    for t in tables[1:]:
        out = out.merge(t, on=["speaker_id", "y"], how="inner")
    return out


def run_one(
    panel: str,
    lang: str,
    cfg_name: str,
    spk_table: pd.DataFrame,
    args,
    rng: np.random.Generator,
) -> Tuple[List[dict], List[dict]]:
    seeds = SEEDS if args.seeds == "all" else [int(x) for x in args.seeds.split(",")]
    y = spk_table["y"].values.astype(int)
    p_by_seed = probabilities_by_seed_matrix(spk_table, seeds)
    point, intervals, _ = bootstrap_metrics_table1(
        y,
        p_by_seed,
        args.threshold,
        args.n_bootstrap,
        args.ci,
        rng,
        stratified=not args.unstratified,
    )

    ci_rows = []
    for m in METRIC_NAMES:
        lo, hi = intervals.get(m, (float("nan"), float("nan")))
        ci_rows.append(
            {
                "panel": panel,
                "test_set": "TAUKADIAL held-out"
                if panel == "A"
                else "Greek ADReSS-M (zero-shot)",
                "lang": lang,
                "config": cfg_name,
                "n_speakers": len(y),
                "n_patients": int((y == 1).sum()),
                "n_controls": int((y == 0).sum()),
                "metric": m,
                "point_estimate": point[m],
                "ci_low": lo,
                "ci_high": hi,
            }
        )
    cm_row = {
        "panel": panel,
        "test_set": ci_rows[0]["test_set"],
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
        "n_patients": int((y == 1).sum()),
        "n_controls": int((y == 0).sum()),
    }
    return ci_rows, [cm_row]


def run(args):
    os.makedirs(OUT_DIR, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    seeds = SEEDS if args.seeds == "all" else [int(x) for x in args.seeds.split(",")]

    all_ci: List[dict] = []
    all_cm: List[dict] = []

    gr_raw = torch.load(
        os.path.join(FEATURE_DIR, "gr_test.pth"), map_location="cpu", weights_only=False
    )
    gr_from, gr_targets = greek_target_stats()

    for lang, cfg_name in PRIMARY.items():
        test_pth = os.path.join(FEATURE_DIR, f"{lang}_test.pth")
        test_dict = torch.load(test_pth, map_location="cpu", weights_only=False)
        print(f"[Panel A] {lang}/{cfg_name}")
        spk_table = collect_cross_seed_speaker_table(lang, cfg_name, seeds, test_dict)
        ci_rows, cm_rows = run_one("A", lang, cfg_name, spk_table, args, rng)
        all_ci.extend(ci_rows)
        all_cm.extend(cm_rows)
        f1 = next(r for r in ci_rows if r["metric"] == "f1")
        print(
            f"  TAUK n={f1['n_speakers']} F1 {f1['point_estimate']:.3f} "
            f"[{f1['ci_low']:.3f}, {f1['ci_high']:.3f}]"
        )

        print(f"[Panel B] {lang}/{cfg_name} → Greek")
        test_gr = renormalise_gr_test(gr_raw, gr_from, gr_targets[lang])
        gr_table = collect_greek_cross_seed_table(lang, cfg_name, seeds, test_gr)
        ci_rows, cm_rows = run_one("B", lang, cfg_name, gr_table, args, rng)
        all_ci.extend(ci_rows)
        all_cm.extend(cm_rows)
        f1 = next(r for r in ci_rows if r["metric"] == "f1")
        print(
            f"  Greek n={f1['n_speakers']} F1 {f1['point_estimate']:.3f} "
            f"[{f1['ci_low']:.3f}, {f1['ci_high']:.3f}]"
        )

    long_path = os.path.join(OUT_DIR, args.out_long)
    wide_path = os.path.join(OUT_DIR, args.out_wide)
    pd.DataFrame(all_ci).to_csv(long_path, index=False)

    wide = []
    for (panel, lang, cfg), g in pd.DataFrame(all_ci).groupby(["panel", "lang", "config"]):
        row = {"panel": panel, "lang": lang, "config": cfg}
        row["test_set"] = g["test_set"].iloc[0]
        row["n_speakers"] = int(g["n_speakers"].iloc[0])
        for _, r in g.iterrows():
            m = r["metric"]
            row[f"{m}_point"] = r["point_estimate"]
            row[f"{m}_ci_low"] = r["ci_low"]
            row[f"{m}_ci_high"] = r["ci_high"]
        wide.append(row)
    pd.DataFrame(wide).to_csv(wide_path, index=False)
    cm_path = os.path.join(OUT_DIR, args.out_cm)
    pd.DataFrame(all_cm).to_csv(cm_path, index=False)

    meta = {
        "primary_config_map": PRIMARY,
        "n_bootstrap": args.n_bootstrap,
        "point_estimand": "table1_mean_across_seeds",
        "greek_renorm": "eval_ensemble_greek_renorm",
    }
    with open(os.path.join(OUT_DIR, args.out_meta), "w") as f:
        json.dump(meta, f, indent=2)

    print(f"\n[FINISH]\n  {long_path}\n  {wide_path}\n  {cm_path}")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--n-bootstrap", type=int, default=2000)
    p.add_argument("--ci", type=float, default=0.95)
    p.add_argument("--threshold", type=float, default=0.5)
    p.add_argument("--seeds", default="all")
    p.add_argument("--unstratified", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out-long", default="bootstrap_primary_panels_long.csv")
    p.add_argument("--out-wide", default="bootstrap_primary_panels_wide.csv")
    p.add_argument("--out-cm", default="bootstrap_primary_panels_cm.csv")
    p.add_argument("--out-meta", default="bootstrap_primary_panels_meta.json")
    return p.parse_args()


if __name__ == "__main__":
    run(parse_args())