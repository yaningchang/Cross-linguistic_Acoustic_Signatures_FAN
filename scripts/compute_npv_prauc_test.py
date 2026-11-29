#!/usr/bin/env python
"""Add NPV and PR-AUC (average precision) to speaker-level test metrics."""
import glob
import os
import re

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score
from torch.utils.data import DataLoader

from cv_ensemble_presplit_v1 import (
    DementiaFeatureDatasetCombo,
    collate_feats_labels,
    device,
    experiment_configs,
    predict_ensemble_logits,
)

ROOT = "result_presplit_all_examples_preprocessed_hidden256_per_dim"
FEATURE_DIR = f"{ROOT}/extracted_features"
MODEL_DIR = f"{ROOT}/models"
OUT = f"{ROOT}/results_ensemble_speaker/detailed_speaker_results.csv"

SEEDS = [0, 1, 7, 42, 123, 555, 888, 999, 1337, 2024]
LANGS = ["zh", "en", "combined"]
_SPK_RE = re.compile(r"(taukdial-\d+)", re.IGNORECASE)


def get_speaker_ids(test_dict):
    spk = test_dict.get("speaker_ids")
    if spk is not None and len(spk) == len(test_dict["labels"]):
        return [str(s) for s in spk]
    paths = test_dict["paths"]
    ids = []
    for p in paths:
        name = os.path.basename(str(p))
        m = _SPK_RE.match(name)
        ids.append(m.group(1) if m else re.sub(r"-\d+\.\w+$", "", name))
    return ids


def speaker_probs_labels(speaker_ids, probs, labels):
    df = pd.DataFrame({"spk": speaker_ids, "p": probs, "y": labels})
    spk = df.groupby("spk", sort=True).agg(p=("p", "mean"), y=("y", "first")).reset_index()
    y = spk["y"].values.astype(int)
    p = spk["p"].values.astype(float)
    pred = (p > 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    spec = tn / (tn + fp) if (tn + fp) else 0.0
    npv = tn / (tn + fn) if (tn + fn) else 0.0
    auc = roc_auc_score(y, p) if len(set(y)) > 1 else float("nan")
    ap = average_precision_score(y, p) if len(set(y)) > 1 else float("nan")
    return ap, npv, rec, spec


def main():
    rows = []
    for seed in SEEDS:
        for lang in LANGS:
            test_pth = os.path.join(FEATURE_DIR, f"{lang}_test.pth")
            test = torch.load(test_pth, map_location="cpu", weights_only=False)
            speaker_ids = get_speaker_ids(test)
            for cfg in experiment_configs:
                paths = sorted(
                    glob.glob(os.path.join(MODEL_DIR, f"model_{lang}_{cfg['name']}_s{seed}_f[0-9].pth"))
                )
                if not paths:
                    continue
                ckpts = [torch.load(p, map_location=device) for p in paths]
                input_dim = ckpts[0]["input_dim"]
                fold_models = [(i, c["state_dict"]) for i, c in enumerate(ckpts)]
                ds = DementiaFeatureDatasetCombo(
                    test["time"],
                    test["egemaps"],
                    test["stft"],
                    test["labels"],
                    **{k: cfg[k] for k in ["use_time", "use_ege", "use_stft"]},
                )
                loader = DataLoader(ds, batch_size=8, shuffle=False, collate_fn=collate_feats_labels)
                logits, labels = predict_ensemble_logits(fold_models, input_dim, loader)
                probs = torch.sigmoid(logits).numpy()
                y = labels.numpy().astype(int)
                ap, npv, rec, spec = speaker_probs_labels(speaker_ids, probs, y)
                rows.append(
                    dict(seed=seed, lang=lang, experiment=cfg["name"], ap=ap, npv=npv)
                )
    extra = pd.DataFrame(rows)
    base = pd.read_csv(OUT)
    merged = base.merge(extra, on=["seed", "lang", "experiment"], how="left")
    merged.to_csv(OUT, index=False)
    best = {"en": "time", "zh": "stft", "combined": "stft"}
    print("=== Best config: mean AP (PR-AUC) and NPV over seeds ===")
    for lang, cfg in best.items():
        sub = merged[(merged.lang == lang) & (merged.experiment == cfg)]
        print(
            f"{lang}/{cfg}: PR-AUC={sub.ap.mean():.2f}±{sub.ap.std():.2f} "
            f"NPV={sub.npv.mean():.2f}±{sub.npv.std():.2f}"
        )


if __name__ == "__main__":
    main()
