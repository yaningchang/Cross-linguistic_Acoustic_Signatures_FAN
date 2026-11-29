# dump_greek_scores.py
# Regenerate per-recording Greek zero-shot scores (no retraining) for the
# selected best config per source language, using saved checkpoints.
# Mirrors eval_ensemble_greek_renorm.py renormalisation exactly.
import os, glob, copy, torch, numpy as np, pandas as pd
from torch.utils.data import DataLoader
from cv_ensemble_presplit_v1 import (DownstreamModelTime, DementiaFeatureDatasetCombo,
                     collate_feats_labels, experiment_configs,
                     predict_ensemble_logits, device)

SEEDS = [0, 1, 7, 42, 123, 555, 888, 999, 1337, 2024]
# selected best config per source language (matches Table 1 bolded configs)
SELECTED = {'en': 'time', 'zh': 'stft', 'combined': 'stft'}

BASE = 'result_presplit_all_examples_preprocessed_hidden256_per_dim'
FEATURE_DIR = os.path.join(BASE, 'extracted_features')
MODEL_DIR   = os.path.join(BASE, 'models')
OUT_DIR     = os.path.join(BASE, 'greek_calibration')
STATS_PATH  = os.path.join(FEATURE_DIR, 'normalisation_stats.pth')
os.makedirs(OUT_DIR, exist_ok=True)

norm_stats = torch.load(STATS_PATH, map_location='cpu', weights_only=False)

def _weighted_avg_stats(stats_a, stats_b, n_a, n_b):
    out = {}; w_a, w_b = n_a/(n_a+n_b), n_b/(n_a+n_b)
    for feat in stats_a:
        if feat not in stats_b: continue
        mu_a, sd_a = stats_a[feat]; mu_b, sd_b = stats_b[feat]
        mu = w_a*mu_a + w_b*mu_b
        var = (w_a*sd_a**2 + w_b*sd_b**2 + w_a*(mu_a-mu)**2 + w_b*(mu_b-mu)**2)
        out[feat] = (mu, torch.sqrt(var))
    return out

n_zh = len(torch.load(os.path.join(FEATURE_DIR,'zh_train.pth'),map_location='cpu',weights_only=False)['labels'])
n_en = len(torch.load(os.path.join(FEATURE_DIR,'en_train.pth'),map_location='cpu',weights_only=False)['labels'])
combined_target_stats = _weighted_avg_stats(norm_stats['ZH'], norm_stats['EN'], n_zh, n_en)
TARGET_STATS = {'zh':norm_stats['ZH'],'en':norm_stats['EN'],'combined':combined_target_stats}

def renormalise(gr_data, from_stats, to_stats):
    out = copy.deepcopy(gr_data)
    for feat in ['time','egemaps','stft']:
        if feat not in from_stats or feat not in to_stats: continue
        if not out.get(feat): continue
        mu_from, sd_from = from_stats[feat]; mu_to, sd_to = to_stats[feat]
        out[feat] = [((t.float()*sd_from + mu_from) - mu_to)/(sd_to + 1e-12) for t in out[feat]]
    return out

cfg_by_name = {c['name']: c for c in experiment_configs}
test_raw = torch.load(os.path.join(FEATURE_DIR,'gr_test.pth'), map_location='cpu', weights_only=False)

long_rows = []
for lang, cfg_name in SELECTED.items():
    cfg = cfg_by_name[cfg_name]
    test = renormalise(test_raw, norm_stats['GR'], TARGET_STATS[lang])
    seed_probs = []   # list of arrays [n]
    labels_ref = None
    for seed in SEEDS:
        paths = sorted(glob.glob(os.path.join(MODEL_DIR, f"model_{lang}_{cfg_name}_s{seed}_f[0-9].pth")))
        if not paths:
            print(f"WARN no ckpt {lang} {cfg_name} s{seed}"); continue
        ckpts = [torch.load(p, map_location=device) for p in paths]
        input_dim = ckpts[0]['input_dim']
        fold_models = [(i, c['state_dict']) for i, c in enumerate(ckpts)]
        ds = DementiaFeatureDatasetCombo(test['time'], test['egemaps'], test['stft'], test['labels'],
                                         **{k: cfg[k] for k in ['use_time','use_ege','use_stft']})
        loader = DataLoader(ds, batch_size=8, shuffle=False, collate_fn=collate_feats_labels)
        logits, labels = predict_ensemble_logits(fold_models, input_dim, loader)
        probs = torch.sigmoid(logits).numpy().ravel()
        seed_probs.append(probs)
        if labels_ref is None: labels_ref = labels.numpy().astype(int).ravel()
    seed_probs = np.vstack(seed_probs)              # [n_seeds, n]
    mean_prob = seed_probs.mean(axis=0)             # average across seeds
    sd_prob = seed_probs.std(axis=0)
    for i in range(len(labels_ref)):
        long_rows.append({'lang':lang,'config':cfg_name,'rec':i,
                          'true_label':int(labels_ref[i]),
                          'mean_prob':float(mean_prob[i]),'sd_prob':float(sd_prob[i])})
    # also save the full seed matrix per lang
    np.save(os.path.join(OUT_DIR, f'seed_probs_{lang}.npy'), seed_probs)
    np.save(os.path.join(OUT_DIR, f'labels_{lang}.npy'), labels_ref)
    print(f"{lang:8s} {cfg_name:5s}: n={len(labels_ref)} pos={int(labels_ref.sum())} "
          f"neg={int((labels_ref==0).sum())} seeds={seed_probs.shape[0]}")

df = pd.DataFrame(long_rows)
df.to_csv(os.path.join(OUT_DIR,'greek_per_recording_scores.csv'), index=False)
print('saved ->', os.path.join(OUT_DIR,'greek_per_recording_scores.csv'), 'rows', len(df))
