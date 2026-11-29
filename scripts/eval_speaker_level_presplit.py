# eval_speaker_level_presplit.py
# -----------------------------------------------------------------------------
# Speaker-level re-evaluation of the *manuscript* (presplit) models.
#
# This mirrors eval_ensemble_presplit.py EXACTLY (same v1 imports, same model
# paths, same ensembling, and NO extra normalisation, the path that reproduced
# the recording-level Table 2) but adds one step before scoring:
#
#   per-recording probability  --(mean per speaker)-->  one probability/speaker
#   --(threshold 0.5)-->  one prediction/speaker  --> F1/UAR/ACC/AUC over speakers
#
# Rationale: TAUKADIAL has 3 picture-description recordings per speaker, so the
# 60 test recordings/language come from only ~20 speakers. Recordings within a
# speaker are not independent; the clinically meaningful (and challenge-standard)
# unit is the speaker.
#
# NOTE on Greek (ADReSS-M): the Greek test set has 1 recording per speaker, so
# speaker-level == recording-level there and no aggregation is needed; this
# script therefore only re-scores zh / en / combined (the TAUKADIAL test set).
#
# Output (in OUT_DIR):
#   detailed_speaker_results.csv  - one row per (seed, lang, experiment)
#   speaker_level_summary.csv     - mean +/- std across seeds per (lang, exp)
# -----------------------------------------------------------------------------
import os, glob, re
import torch
import numpy as np
import pandas as pd
from torch.utils.data import DataLoader
from sklearn.metrics import (roc_auc_score, average_precision_score, f1_score,
                             precision_score, recall_score, confusion_matrix)

# Reuse the SAME components used to produce the reported Table 2 numbers.
from cv_ensemble_presplit_v1 import (
    DownstreamModelTime, DementiaFeatureDatasetCombo, collate_feats_labels,
    experiment_configs, predict_ensemble_logits, device,
)

SEEDS = [0, 1, 7, 42, 123, 555, 888, 999, 1337, 2024]
LANGS = ['zh', 'en', 'combined']

ROOT = 'result_presplit_all_examples_preprocessed_hidden256_per_dim'
FEATURE_DIR = f'{ROOT}/extracted_features'
MODEL_DIR   = f'{ROOT}/models'
OUT_DIR     = f'{ROOT}/results_ensemble_speaker'
os.makedirs(OUT_DIR, exist_ok=True)

_SPK_RE = re.compile(r'(taukdial-\d+)', re.IGNORECASE)


def get_speaker_ids(test_dict):
    """Return one speaker id per recording, in dataset order.

    Prefers an explicit 'speaker_ids' field; otherwise parses it from the
    recording paths (e.g. 'taukdial-002-1.wav' -> 'taukdial-002').
    """
    spk = test_dict.get('speaker_ids')
    if spk is not None and len(spk) == len(test_dict['labels']):
        return [str(s) for s in spk]
    paths = test_dict.get('paths')
    if paths is None:
        raise KeyError("Test .pth has neither 'speaker_ids' nor 'paths'; "
                       "cannot aggregate to speaker level.")
    ids = []
    for p in paths:
        name = os.path.basename(str(p))
        m = _SPK_RE.match(name)
        # Fall back to filename without the trailing '-N.wav' if regex misses.
        ids.append(m.group(1) if m else re.sub(r'-\d+\.\w+$', '', name))
    return ids


def speaker_metrics(speaker_ids, probs, labels):
    """Aggregate recording probabilities to speakers, then score."""
    df = pd.DataFrame({'spk': speaker_ids, 'p': probs, 'y': labels})
    spk = df.groupby('spk', sort=True).agg(p=('p', 'mean'), y=('y', 'first')).reset_index()

    # Sanity: a speaker must carry a single consistent label.
    lab_consistency = df.groupby('spk')['y'].nunique()
    if (lab_consistency > 1).any():
        bad = lab_consistency[lab_consistency > 1].index.tolist()
        raise ValueError(f"Inconsistent labels within speaker(s): {bad}")

    y = spk['y'].values.astype(int)
    p = spk['p'].values.astype(float)
    pred = (p > 0.5).astype(int)

    auc = roc_auc_score(y, p) if len(set(y)) > 1 else float('nan')
    f1 = f1_score(y, pred, zero_division=0)
    acc = float((pred == y).mean())
    prec = precision_score(y, pred, zero_division=0)
    rec = recall_score(y, pred, zero_division=0)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    npv = tn / (tn + fn) if (tn + fn) > 0 else float('nan')
    uar = (rec + spec) / 2.0  # same UAR definition as metrics_from_logits
    ap = average_precision_score(y, p) if len(set(y)) > 1 else float('nan')
    return dict(n_speakers=len(spk), uar=uar, acc=acc, f1=f1, auc=auc, ap=ap,
                precision=prec, recall=rec, specificity=spec, npv=npv)


def run():
    detailed = []
    for seed in SEEDS:
        for lang in LANGS:
            test_pth = os.path.join(FEATURE_DIR, f'{lang}_test.pth')
            if not os.path.exists(test_pth):
                continue
            test = torch.load(test_pth, map_location='cpu', weights_only=False)
            speaker_ids = get_speaker_ids(test)

            for cfg in experiment_configs:
                paths = sorted(glob.glob(os.path.join(
                    MODEL_DIR, f"model_{lang}_{cfg['name']}_s{seed}_f[0-9].pth")))
                if not paths:
                    continue
                ckpts = [torch.load(p, map_location=device) for p in paths]
                input_dim = ckpts[0]['input_dim']
                fold_models = [(i, c['state_dict']) for i, c in enumerate(ckpts)]

                # IMPORTANT: use raw test tensors exactly like eval_ensemble_presplit.py
                # (no extra norm_stats) so recording-level numbers reproduce Table 2.
                ds = DementiaFeatureDatasetCombo(
                    test['time'], test['egemaps'], test['stft'], test['labels'],
                    **{k: cfg[k] for k in ['use_time', 'use_ege', 'use_stft']})
                loader = DataLoader(ds, batch_size=8, shuffle=False,
                                    collate_fn=collate_feats_labels)

                logits, labels = predict_ensemble_logits(fold_models, input_dim, loader)
                probs = torch.sigmoid(logits).numpy()
                y = labels.numpy().astype(int)

                m = speaker_metrics(speaker_ids, probs, y)
                m.update(seed=seed, lang=lang, experiment=cfg['name'], folds=len(paths))
                detailed.append(m)
                print(f"seed {seed:>4} | {lang:>8} | {cfg['name']:>10} | "
                      f"n_spk={m['n_speakers']:>2} | UAR={m['uar']:.3f} "
                      f"F1={m['f1']:.3f} ACC={m['acc']:.3f} AUC={m['auc']:.3f}")

    df = pd.DataFrame(detailed)
    cols = ['seed', 'lang', 'experiment', 'n_speakers', 'uar', 'acc', 'f1',
            'auc', 'ap', 'precision', 'recall', 'specificity', 'npv', 'folds']
    df = df[cols]
    df.to_csv(os.path.join(OUT_DIR, 'detailed_speaker_results.csv'), index=False)

    # Mean +/- SD across seeds, mirroring the Table 2 layout.
    summary = (df.groupby(['lang', 'experiment'])[['f1', 'uar', 'acc', 'auc']]
                 .agg(['mean', 'std']).reset_index())
    summary.columns = ['lang', 'experiment',
                       'F1_mean', 'F1_std', 'UAR_mean', 'UAR_std',
                       'ACC_mean', 'ACC_std', 'AUC_mean', 'AUC_std']
    summary['Seed_Count'] = df.groupby(['lang', 'experiment'])['seed'].nunique().values
    summary.to_csv(os.path.join(OUT_DIR, 'speaker_level_summary.csv'), index=False)

    print('\n=== Speaker-level summary (mean across seeds) ===')
    for _, r in summary.iterrows():
        print(f"{r['lang']:>8} | {r['experiment']:>10} | "
              f"F1={r['F1_mean']:.3f}+/-{r['F1_std']:.3f} | "
              f"UAR={r['UAR_mean']:.3f}+/-{r['UAR_std']:.3f} | "
              f"ACC={r['ACC_mean']:.3f} | AUC={r['AUC_mean']:.3f}")
    print(f"\n[FINISH] Wrote:\n  {OUT_DIR}/detailed_speaker_results.csv"
          f"\n  {OUT_DIR}/speaker_level_summary.csv")


if __name__ == '__main__':
    run()
