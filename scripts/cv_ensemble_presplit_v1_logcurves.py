#!/usr/bin/env python
import os, random, argparse, torch
import numpy as np
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import f1_score, roc_auc_score, precision_score, recall_score, confusion_matrix
import pandas as pd
from torch.nn.utils.rnn import pad_sequence
from torch.amp import autocast, GradScaler

# ── 1. Global Feature Names and Group Definitions ──────────────────────────────────────────────
TIME_FEATURE_NAMES = [
    'voiced_unvoiced_ratio', 'mean_voiced_duration', 'mean_unvoiced_duration',
    'pause_frequency', 'mean_pause_duration', 'pause_speech_ratio',
    'voice_onset', 'voice_offset', 'total_voiced_time',
    'pitch_mean', 'pitch_std', 'speech_rate',
    'attack_time', 'decay_time', 'sustain_level', 'release_time',
    'autocorr_peak', 'estimated_f0', 'autocorr_entropy',
    'teager_energy', 'teager_diff', 'amp_env_change', 'amp_fluct_freq',
    'fine_mean', 'fine_variance', 'fine_skewness', 'fine_kurtosis',
    'jitter', 'shimmer'
]

TD_GROUPS = {
    "Voicing": list(range(0, 9)), "MacroProsody": list(range(9, 12)),
    "ADSR": list(range(12, 16)), "AutocorrHarmonics": list(range(16, 19)),
    "TeagerAmpDynamics": list(range(19, 23)), "FineStats": list(range(23, 27)),
    "MicroProsody": list(range(27, 29)),
}
EGE_GROUPS = {
    'Pitch': list(range(0, 10)), 'Energy': list(range(10, 20)),
    'VoiceQuality': list(range(30, 40)), 'Formant': list(range(40, 58)),
    'Spectral': list(range(20, 30)) + list(range(58, 81)), 'Temporal': list(range(81, 88))
}
STFT_GROUPS = {f"Band{i+1}": list(range([0,25,50,100,150,201][i], [0,25,50,100,150,201][i+1])) for i in range(5)}

ES_ALPHA, ES_DELTA = 0.7, 1e-4
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ── 2. Tool Functions and Data Processing ──────────────────────────────────────────────────
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def parse_ids(path_str):
    """Parse file path to get speaker ID (Person ID)"""
    base = os.path.splitext(os.path.basename(path_str))[0]
    parts = base.split('-')
    person_id = '-'.join(parts[:2])
    orig_id   = '-'.join(parts[:3])
    return person_id, orig_id

def check_leakage(paths_train, paths_test, tag=""):
    """Check if there is speaker leakage between training and testing sets"""
    train_person = {parse_ids(p)[0] for p in paths_train}
    test_person_set = {parse_ids(p)[0] for p in paths_test}
    leak_groups = len(test_person_set & train_person)
    
    print(f"\n[LEAK CHECK] {tag}: Overlapping Speaker Count = {leak_groups}")
    if leak_groups > 0:
        print(f"⚠️ Warning: Found {leak_groups} speakers appearing in both training and testing sets!")
    else:
        print(f"✅ Safe: No speaker overlap between training and testing sets.")

def split_features_by_speaker(features_dict, test_ratio=0.2, seed=None):
    speaker_ids = sorted(set(features_dict['speaker_ids']))
    rng = random.Random(seed)
    rng.shuffle(speaker_ids)
    n_test = int(len(speaker_ids) * test_ratio)
    test_speakers = set(speaker_ids[:n_test])
    train_idx = [i for i, spk in enumerate(features_dict['speaker_ids']) if spk not in test_speakers]
    test_idx  = [i for i, spk in enumerate(features_dict['speaker_ids']) if spk in test_speakers]
    out = {}
    for k in ['time','egemaps','stft','labels','paths','speaker_ids']:
        if k in features_dict:
            v = features_dict[k]
            out[k] = ([v[i] for i in train_idx], [v[i] for i in test_idx])
    return out

def balance_by_downsampling(indices, labels, seed=42):
    rng = random.Random(seed)
    pos_idx = [i for i in indices if labels[i] == 1]
    neg_idx = [i for i in indices if labels[i] == 0]
    n_min = min(len(pos_idx), len(neg_idx))
    pos_sel = rng.sample(pos_idx, n_min)
    neg_sel = rng.sample(neg_idx, n_min)
    return pos_sel + neg_sel

def collate_feats_labels(batch):
    feats = [b[0] for b in batch]
    labels = torch.stack([b[1] for b in batch])
    return pad_sequence(feats, batch_first=True), labels

def make_balanced_loader(dataset, batch_size):
    labs = np.array([dataset[i][1].item() for i in range(len(dataset))])
    cnt  = np.bincount(labs.astype(int), minlength=2)
    w    = 1.0 / (cnt + 1e-6)
    sw   = w[labs.astype(int)]
    sampler = WeightedRandomSampler(sw, num_samples=len(dataset), replacement=True)
    return DataLoader(dataset, batch_size=batch_size, sampler=sampler, collate_fn=collate_feats_labels, drop_last=True)

# ── Filter Features by Config ─────────────────────────────────────────────────────────
def filter_features(features, config):
    def maybe(lst, flag):
        return lst if flag and lst else []
    cfg = {
        'use_time': config.get('use_time', False),
        'use_ege':  config.get('use_ege', False),
        'use_stft': config.get('use_stft', False)
    }
    out = {
        'time':      maybe(features['time'], cfg['use_time']),
        'egemaps':   maybe(features['egemaps'], cfg['use_ege']),
        'stft':      maybe(features['stft'], cfg['use_stft']),
        'labels':    features['labels'],
        'paths':     features.get('paths', []),
        'speaker_ids': features.get('speaker_ids', [])
    }
    return out, cfg

# ── Generate Feature Names ─────────────────────────────────────────────────────────
def generate_feature_names(config, dims):
    names = []
    if config.get('use_time', False):
        names += TIME_FEATURE_NAMES
    if config.get('use_ege', False):
        names += ege_feature_names[:dims.get('ege',0)]
    if config.get('use_stft', False):
        names += stft_feature_names[:dims.get('stft',0)]
    return names

# ── 3. Model and Dataset ─────────────────────────────────────────────────
class DementiaFeatureDatasetCombo(Dataset):
    def __init__(self, time_list, ege_list, stft_list, labels, use_time=True, use_ege=True, use_stft=True):
        self.time_list, self.ege_list, self.stft_list, self.labels = time_list, ege_list, stft_list, labels
        self.cfg = {'use_time': use_time, 'use_ege': use_ege, 'use_stft': use_stft}
    def __len__(self):
        return len(self.labels)
    def __getitem__(self, idx):
        p = []
        if self.cfg['use_time'] and self.time_list: p.append(self.time_list[idx])
        if self.cfg['use_ege'] and self.ege_list:   p.append(self.ege_list[idx])
        if self.cfg['use_stft'] and self.stft_list:
            s = self.stft_list[idx]
            if s.dim() == 2 and s.shape[0] > 1: s = torch.log1p(s).mean(dim=0, keepdim=True)
            p.append(s)
        feat = torch.cat(p, dim=1) if p else torch.zeros(1,1)
        return feat, torch.tensor(self.labels[idx], dtype=torch.float)

class DownstreamModelTime(nn.Module):
    def __init__(self, input_dim, hidden_dim=256, dropout=0.6):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim), nn.BatchNorm1d(hidden_dim), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim), nn.BatchNorm1d(hidden_dim), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1)
        )
    def forward(self, x):
        f = x.mean(dim=1) if x.dim() == 3 else x
        return self.net(f).squeeze(-1)

# ── 4. Training and Evaluation Core ────────────────────────────────────────────────────────
def eval_one_epoch(model, loader, criterion):
    model.eval()
    all_l, all_p, all_pr = [], [], []
    loss_sum, n_seen = 0.0, 0
    with torch.no_grad():
        for feats, labs in loader:
            feats, labs = feats.to(device), labs.to(device)
            logits = model(feats); prob = torch.sigmoid(logits)
            # accumulate real average loss (LOGCURVES: v1 returned a 0 placeholder here)
            loss_sum += criterion(logits, labs).item() * labs.size(0); n_seen += labs.size(0)
            all_l += labs.cpu().tolist(); all_p += (prob>0.5).long().cpu().tolist(); all_pr += prob.cpu().tolist()
    loss = loss_sum / n_seen if n_seen > 0 else 0.0
    auc = roc_auc_score(all_l, all_pr) if len(set(all_l))>1 else 0
    f1 = f1_score(all_l, all_p, zero_division=0)
    acc = np.mean(np.array(all_p)==np.array(all_l))
    prec = precision_score(all_l, all_p, zero_division=0)
    rec = recall_score(all_l, all_p, zero_division=0)
    
    cm = confusion_matrix(all_l, all_p, labels=[0,1])
    tn, fp, fn, tp = cm.ravel()
    spec = tn / (tn + fp) if (tn + fp) > 0 else 0
    uar = (rec + spec) / 2
    
    return loss, acc, f1, auc, prec, rec, spec, uar, cm

def run_training(model, loader_tr, loader_va, optimizer, criterion, epochs, patience=15,
                 loader_tr_eval=None, history=None, tag=None):
    scaler = GradScaler(enabled=(device.type=="cuda"))
    best_score, no_imp, best_state = -float('inf'), 0, None
    best_epoch, last_epoch = -1, -1
    for ep in range(epochs):
        model.train()
        for feats, labs in loader_tr:
            feats, labs = feats.to(device), labs.to(device)
            optimizer.zero_grad()
            with autocast(device_type=device.type, enabled=(device.type=="cuda")):
                loss = criterion(model(feats), labs)
            scaler.scale(loss).backward(); scaler.step(optimizer); scaler.update()
        
        v_loss, v_acc, v_f1, v_auc, v_prec, v_rec, v_spec, v_uar, _ = eval_one_epoch(model, loader_va, criterion)
        # LOGCURVES: evaluate on the (unsampled) training set to capture the train/val gap
        if loader_tr_eval is not None:
            t_loss, t_acc, t_f1, t_auc, _, _, _, t_uar, _ = eval_one_epoch(model, loader_tr_eval, criterion)
        else:
            t_loss = t_acc = t_f1 = t_auc = t_uar = float('nan')
        score = ES_ALPHA * v_f1 + (1 - ES_ALPHA) * v_auc
        is_best = score > best_score + ES_DELTA
        if is_best:
            best_score = score
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_imp = 0; best_epoch = ep
            print(f"    ep {ep:3d}: score={score:.4f} (F1={v_f1:.3f}, AUC={v_auc:.3f}) ✓ (new best)")
        else: no_imp += 1
        last_epoch = ep
        if history is not None:
            row = dict(tag or {})
            row.update(dict(epoch=ep,
                            train_loss=t_loss, train_acc=t_acc, train_f1=t_f1, train_auc=t_auc, train_uar=t_uar,
                            val_loss=v_loss, val_acc=v_acc, val_f1=v_f1, val_auc=v_auc, val_uar=v_uar,
                            score=score, is_best=bool(is_best)))
            history.append(row)
        if no_imp >= patience: break
    if best_state: model.load_state_dict(best_state)
    # LOGCURVES: stamp stop/best epoch onto this run's rows (matched by tag)
    if history is not None and tag is not None:
        for row in history:
            if all(row.get(k) == v for k, v in tag.items()):
                row['stop_epoch'] = last_epoch
                row['best_epoch'] = best_epoch
    return model

def cv_and_final_train(train_dict, config, cv_folds, batch_size, epochs, seed, lang=None, curve_log=None):
    """
    Perform cross-validation and final full-data training.
    Has integrated the rigorous training logic of V1 and speaker-level validation set splitting to prevent Data Leakage.
    """
    y, g = np.array(train_dict['labels']), np.array(train_dict['speaker_ids'])
    sgkf = StratifiedGroupKFold(n_splits=cv_folds, shuffle=True, random_state=seed)
    for i, (tr_idx, va_idx) in enumerate(sgkf.split(np.zeros(len(y)), y, groups=g)):
        # Verify stratification
        tr_labels = y[tr_idx]
        va_labels = y[va_idx]
        print(f"Fold {i} | Train MCI: {sum(tr_labels)/len(tr_labels):.1%} | Val MCI: {sum(va_labels)/len(va_labels):.1%}")
    
    feat_mapping = {'time': 'use_time', 'egemaps': 'use_ege', 'stft': 'use_stft'}
    
    # Calculate input dimension
    input_dim = 0
    for f_k, c_k in feat_mapping.items():
        if config[c_k]: 
            input_dim += train_dict[f_k][0].shape[1]

    fold_results = []
    print(f"\n[INFO] Starting {cv_folds}-Fold Cross-Validation (with V1 Weights and Leakage Check)...")
    
    # 1. Cross-Validation Phase
    for i, (tr_idx, va_idx) in enumerate(sgkf.split(np.zeros(len(y)), y, g)):
        # Silent Leakage Check: Ensure no speaker overlap between training and validation sets
        if set(g[tr_idx]).intersection(set(g[va_idx])):
            raise RuntimeError(f"❌ Fold {i} found speaker overlap leading to data leakage!")
            
        pos = int(y[tr_idx].sum())
        neg = len(tr_idx) - pos
        p_weight = torch.tensor([neg/pos], device=device) if pos > 0 else torch.tensor([1.0], device=device)
        print(f"  Fold {i}: {len(tr_idx)} training samples "
        f"(pos={pos}, neg={neg}, ratio={pos/neg:.2f}), "
        f"pos_weight={p_weight.item():.3f}")

        
        # Establish Dataset
        ds_tr = DementiaFeatureDatasetCombo(
            [train_dict['time'][j] for j in tr_idx] if config['use_time'] else [],
            [train_dict['egemaps'][j] for j in tr_idx] if config['use_ege'] else [],
            [train_dict['stft'][j] for j in tr_idx] if config['use_stft'] else [],
            [y[j] for j in tr_idx],
            **{v: config[v] for v in feat_mapping.values()}
        )
        
        ds_va = DementiaFeatureDatasetCombo(
            [train_dict['time'][j] for j in va_idx] if config['use_time'] else [],
            [train_dict['egemaps'][j] for j in va_idx] if config['use_ege'] else [],
            [train_dict['stft'][j] for j in va_idx] if config['use_stft'] else [],
            [y[j] for j in va_idx],
            **{v: config[v] for v in feat_mapping.values()}
        )
        
        model = DownstreamModelTime(input_dim).to(device)
        # Set up optimizer with weight decay
        optimizer = optim.Adam(model.parameters(), lr=1e-4, weight_decay=1e-3)
        criterion = nn.BCEWithLogitsLoss()
        
        # LOGCURVES: private generator so this extra eval loader never draws from the
        # GLOBAL RNG (each DataLoader iteration consumes one global RNG value otherwise),
        # keeping the training RNG stream bit-identical to cv_ensemble_presplit_v1.py.
        loader_tr_eval = DataLoader(ds_tr, batch_size=batch_size, shuffle=False,
                                    collate_fn=collate_feats_labels,
                                    generator=torch.Generator().manual_seed(0))
        tag = {'lang': lang, 'config': config['name'], 'seed': seed, 'split': f'cv{i}'}
        model = run_training(model, make_balanced_loader(ds_tr, batch_size), 
                             DataLoader(ds_va, batch_size=batch_size, shuffle=False, collate_fn=collate_feats_labels), 
                             optimizer, criterion, epochs,
                             loader_tr_eval=loader_tr_eval, history=curve_log, tag=tag)
        fold_results.append((i, model.state_dict()))

    # 2. Final Full-Data Training Phase
    print(f"[INFO] Cross-validation completed, starting final full-data training (executing speaker-level 80/20 split)...")
    
    # Get unique speaker list and shuffle
    unique_spks = sorted(set(train_dict['speaker_ids']))
    rng_final = random.Random(seed)
    rng_final.shuffle(unique_spks)
    
    # Calculate split point
    n_va_spk = int(len(unique_spks) * 0.2)
    va_spk_set = set(unique_spks[:n_va_spk])
    
    # According to speaker ID, get corresponding data indices
    tr_idx_final = [i for i, spk in enumerate(train_dict['speaker_ids']) if spk not in va_spk_set]
    va_idx_final = [i for i, spk in enumerate(train_dict['speaker_ids']) if spk in va_spk_set]
    
    # Establish final training and validation Dataset
    ds_full_tr = DementiaFeatureDatasetCombo(
        [train_dict['time'][j] for j in tr_idx_final] if config['use_time'] else [],
        [train_dict['egemaps'][j] for j in tr_idx_final] if config['use_ege'] else [],
        [train_dict['stft'][j] for j in tr_idx_final] if config['use_stft'] else [],
        [train_dict['labels'][j] for j in tr_idx_final],
        **{v: config[v] for v in feat_mapping.values()}
    )
    
    ds_full_va = DementiaFeatureDatasetCombo(
        [train_dict['time'][j] for j in va_idx_final] if config['use_time'] else [],
        [train_dict['egemaps'][j] for j in va_idx_final] if config['use_ege'] else [],
        [train_dict['stft'][j] for j in va_idx_final] if config['use_stft'] else [],
        [train_dict['labels'][j] for j in va_idx_final],
        **{v: config[v] for v in feat_mapping.values()}
    )
    
    # Calculate pos_weight for the final full-data training
    labels_final_tr = [train_dict['labels'][idx] for idx in tr_idx_final]
    pos_f = sum(labels_final_tr)
    neg_f = len(labels_final_tr) - pos_f
    p_weight_f = torch.tensor([neg_f/pos_f], device=device) if pos_f > 0 else torch.tensor([1.0], device=device)
    
    final_model = DownstreamModelTime(input_dim).to(device)
    final_opt = optim.Adam(final_model.parameters(), lr=1e-4, weight_decay=1e-3)
    final_crit = nn.BCEWithLogitsLoss()

    # LOGCURVES: private generator (see note above) to avoid perturbing the global RNG stream.
    loader_tr_eval_f = DataLoader(ds_full_tr, batch_size=batch_size, shuffle=False,
                                  collate_fn=collate_feats_labels,
                                  generator=torch.Generator().manual_seed(0))
    tag_f = {'lang': lang, 'config': config['name'], 'seed': seed, 'split': 'final'}
    final_model = run_training(
        final_model, 
        make_balanced_loader(ds_full_tr, batch_size), 
        DataLoader(ds_full_va, batch_size=batch_size, shuffle=False, collate_fn=collate_feats_labels), 
        final_opt, final_crit, epochs,
        loader_tr_eval=loader_tr_eval_f, history=curve_log, tag=tag_f
    )
    
    return {'final_model': final_model, 'fold_models': fold_results, 'input_dim': input_dim}

# ── 5. Experiment Workflow ──────────────────────────────────────────────────────

experiment_configs = [
    {'name':'time', 'use_time':True, 'use_ege':False, 'use_stft':False},
    {'name':'ege', 'use_time':False, 'use_ege':True, 'use_stft':False},
    {'name':'stft', 'use_time':False, 'use_ege':False, 'use_stft':True},
    {'name':'time+ege', 'use_time':True, 'use_ege':True, 'use_stft':False},
    {'name':'time+stft', 'use_time':True, 'use_ege':False, 'use_stft':True},
    {'name':'ege+stft', 'use_time':False, 'use_ege':True, 'use_stft':True},
    {'name':'all', 'use_time':True, 'use_ege':True, 'use_stft':True},
]

def train_experiments(lang, args, train_data, test_data):
    results = []
    curve_log = []   # LOGCURVES: per-epoch train/val trajectories for every run
    sub_tests = {}
    if lang == 'combined':
        for s_l in ['zh', 'en']:
            p = os.path.join(args.save_feature_dir, f"{s_l}_test_s{args.seed}.pth")
            if os.path.exists(p):
                sub_tests[s_l] = torch.load(p, map_location=device)

    for cfg in experiment_configs:
        print(f"\n>> Experiment: {cfg['name']} (Seed: {args.seed})")
        dims = {f: train_data[f][0].shape[1] for f in ['time','egemaps','stft'] if train_data[f]}
        res = cv_and_final_train(train_data, cfg, args.cv_folds, args.batch_size_train, args.epochs, args.seed,
                                 lang=lang, curve_log=curve_log)
        
        # 1. Evaluate main test set
        ds_test = DementiaFeatureDatasetCombo(test_data['time'], test_data['egemaps'], test_data['stft'], test_data['labels'], **{v: cfg[v] for v in {'use_time', 'use_ege', 'use_stft'}})
        _, acc, f1, auc, prec, rec, spec, uar, cm = eval_one_epoch(
            res['final_model'], 
            DataLoader(ds_test, batch_size=args.batch_size_train, shuffle=False, collate_fn=collate_feats_labels), 
            nn.BCEWithLogitsLoss()
        )
        row = {'experiment': cfg['name'], 'f1': f1, 'acc': acc, 'auc': auc, 'uar': uar}
        
        # 2. Combined Cross-language Evaluation: Automatically measure the generalization ability on zh/en
        if lang == 'combined':
            for sl, sd in sub_tests.items():
                ds_s = DementiaFeatureDatasetCombo(sd['time'], sd['egemaps'], sd['stft'], sd['labels'], **{k: cfg[k] for k in ['use_time','use_ege','use_stft']})
                _, _, sf1, _, _, _, _, suar, _ = eval_one_epoch(res['final_model'], DataLoader(ds_s, batch_size=args.batch_size_train, shuffle=False, collate_fn=collate_feats_labels), nn.BCEWithLogitsLoss())
                row[f'f1_{sl}'], row[f'uar_{sl}'] = sf1, suar
        results.append(row)
        # LOGCURVES: model-saving intentionally skipped here. The original 840 models are already
        # saved by cv_ensemble_presplit_v1.py and training is deterministic (set_seed), so this
        # run only captures learning curves and must not overwrite the existing checkpoints.

    # LOGCURVES: write per-epoch curves + a non-destructive reproducibility copy of the test metrics
    curves_dir = os.path.join(args.analysis_dir, 'curves')
    logcheck_dir = os.path.join(args.analysis_dir, 'results_logcheck')
    os.makedirs(curves_dir, exist_ok=True)
    os.makedirs(logcheck_dir, exist_ok=True)
    pd.DataFrame(curve_log).to_csv(os.path.join(curves_dir, f"{lang}_curves_s{args.seed}.csv"), index=False)
    pd.DataFrame(results).to_csv(os.path.join(logcheck_dir, f"{lang}_results_s{args.seed}.csv"), index=False)

ege_feature_names = [
    'F0semitoneFrom27.5Hz_sma3nz_amean',
    'F0semitoneFrom27.5Hz_sma3nz_stddevNorm',
    'F0semitoneFrom27.5Hz_sma3nz_percentile20.0',
    'F0semitoneFrom27.5Hz_sma3nz_percentile50.0',
    'F0semitoneFrom27.5Hz_sma3nz_percentile80.0',
    'F0semitoneFrom27.5Hz_sma3nz_pctlrange0-2',
    'F0semitoneFrom27.5Hz_sma3nz_meanRisingSlope',
    'F0semitoneFrom27.5Hz_sma3nz_stddevRisingSlope',
    'F0semitoneFrom27.5Hz_sma3nz_meanFallingSlope',
    'F0semitoneFrom27.5Hz_sma3nz_stddevFallingSlope',
    'loudness_sma3_amean',
    'loudness_sma3_stddevNorm',
    'loudness_sma3_percentile20.0',
    'loudness_sma3_percentile50.0',
    'loudness_sma3_percentile80.0',
    'loudness_sma3_pctlrange0-2',
    'loudness_sma3_meanRisingSlope',
    'loudness_sma3_stddevRisingSlope',
    'loudness_sma3_meanFallingSlope',
    'loudness_sma3_stddevFallingSlope',
    'spectralFlux_sma3_amean',
    'spectralFlux_sma3_stddevNorm',
    'mfcc1_sma3_amean',
    'mfcc1_sma3_stddevNorm',
    'mfcc2_sma3_amean',
    'mfcc2_sma3_stddevNorm',
    'mfcc3_sma3_amean',
    'mfcc3_sma3_stddevNorm',
    'mfcc4_sma3_amean',
    'mfcc4_sma3_stddevNorm',
    'jitterLocal_sma3nz_amean',
    'jitterLocal_sma3nz_stddevNorm',
    'shimmerLocaldB_sma3nz_amean',
    'shimmerLocaldB_sma3nz_stddevNorm',
    'HNRdBACF_sma3nz_amean',
    'HNRdBACF_sma3nz_stddevNorm',
    'logRelF0-H1-H2_sma3nz_amean',
    'logRelF0-H1-H2_sma3nz_stddevNorm',
    'logRelF0-H1-A3_sma3nz_amean',
    'logRelF0-H1-A3_sma3nz_stddevNorm',
    'F1frequency_sma3nz_amean',
    'F1frequency_sma3nz_stddevNorm',
    'F1bandwidth_sma3nz_amean',
    'F1bandwidth_sma3nz_stddevNorm',
    'F1amplitudeLogRelF0_sma3nz_amean',
    'F1amplitudeLogRelF0_sma3nz_stddevNorm',
    'F2frequency_sma3nz_amean',
    'F2frequency_sma3nz_stddevNorm',
    'F2bandwidth_sma3nz_amean',
    'F2bandwidth_sma3nz_stddevNorm',
    'F2amplitudeLogRelF0_sma3nz_amean',
    'F2amplitudeLogRelF0_sma3nz_stddevNorm',
    'F3frequency_sma3nz_amean',
    'F3frequency_sma3nz_stddevNorm',
    'F3bandwidth_sma3nz_amean',
    'F3bandwidth_sma3nz_stddevNorm',
    'F3amplitudeLogRelF0_sma3nz_amean',
    'F3amplitudeLogRelF0_sma3nz_stddevNorm',
    'alphaRatioV_sma3nz_amean',
    'alphaRatioV_sma3nz_stddevNorm',
    'hammarbergIndexV_sma3nz_amean',
    'hammarbergIndexV_sma3nz_stddevNorm',
    'slopeV0-500_sma3nz_amean',
    'slopeV0-500_sma3nz_stddevNorm',
    'slopeV500-1500_sma3nz_amean',
    'slopeV500-1500_sma3nz_stddevNorm',
    'spectralFluxV_sma3nz_amean',
    'spectralFluxV_sma3nz_stddevNorm',
    'mfcc1V_sma3nz_amean',
    'mfcc1V_sma3nz_stddevNorm',
    'mfcc2V_sma3nz_amean',
    'mfcc2V_sma3nz_stddevNorm',
    'mfcc3V_sma3nz_amean',
    'mfcc3V_sma3nz_stddevNorm',
    'mfcc4V_sma3nz_amean',
    'mfcc4V_sma3nz_stddevNorm',
    'alphaRatioUV_sma3nz_amean',
    'hammarbergIndexUV_sma3nz_amean',
    'slopeUV0-500_sma3nz_amean',
    'slopeUV500-1500_sma3nz_amean',
    'spectralFluxUV_sma3nz_amean',
    'loudnessPeaksPerSec',
    'VoicedSegmentsPerSec',
    'MeanVoicedSegmentLengthSec',
    'StddevVoicedSegmentLengthSec',
    'MeanUnvoicedSegmentLength',
    'StddevUnvoicedSegmentLength',
    'equivalentSoundLevel_dBp'
]

stft_feature_names = [f"freq_bin_{i}" for i in range(1, 400//2 + 2)]  # 201 bins

# ── Ensemble inference & metric helpers ──────────────────────────────────
@torch.no_grad()
def predict_ensemble_logits(fold_models, input_dim, loader):
    all_fold_logits = []
    labels_all = None

    for _, s_dict in fold_models:
        m = DownstreamModelTime(input_dim).to(device)
        m.load_state_dict(s_dict); m.eval()
        fold_logits, fold_labs = [], []
        for feats, labs in loader:         # ← loader must be re-iterable
            out = m(feats.to(device)).cpu()
            fold_logits.append(out)
            fold_labs.append(labs)
        fold_logits = torch.cat(fold_logits)
        all_fold_logits.append(fold_logits)
        if labels_all is None:
            labels_all = torch.cat(fold_labs)

    return torch.stack(all_fold_logits).mean(dim=0), labels_all

def metrics_from_logits(logits, labels):
    probs = torch.sigmoid(logits).numpy()
    y = labels.numpy().astype(int)
    preds = (probs > 0.5).astype(int)
    auc  = roc_auc_score(y, probs) if len(set(y)) > 1 else 0.0
    f1   = f1_score(y, preds, zero_division=0)
    acc  = float((preds == y).mean())
    prec = precision_score(y, preds, zero_division=0)
    rec  = recall_score(y, preds, zero_division=0)
    cm   = confusion_matrix(y, preds, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    uar  = (rec + spec) / 2
    return acc, f1, auc, prec, rec, spec, uar, cm

# ── 6. Main Program Flow ────────────────────────────────────────────────────────────
def main():
    p = argparse.ArgumentParser(description="Train with per-epoch logs for learning-curve figures.")
    p.add_argument('--save_feature_dir', default='../result/extracted_features')
    p.add_argument('--analysis_dir', default='../result')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--cv_folds', type=int, default=5)
    p.add_argument('--epochs', type=int, default=100)
    p.add_argument('--batch_size_train', type=int, default=8)
    p.add_argument('--run_experiments', action='store_true') 
    args = p.parse_args(); set_seed(args.seed)

    for lang in ['zh', 'en', 'combined']:
        train_pth = os.path.join(args.save_feature_dir, f"{lang}_train.pth")
        test_pth  = os.path.join(args.save_feature_dir, f"{lang}_test.pth")

        if not os.path.exists(train_pth):
            print(f"[SKIP] Training set not found: {os.path.basename(train_pth)}")
            continue
        if not os.path.exists(test_pth):
            print(f"[SKIP] Test set not found: {os.path.basename(test_pth)}")
            continue

        train_data = torch.load(train_pth, map_location='cpu', weights_only=False)
        test_data  = torch.load(test_pth,  map_location='cpu', weights_only=False)
        print(f"[LOAD] {lang} train: {os.path.basename(train_pth)}")
        print(f"[LOAD] {lang} test:  {os.path.basename(test_pth)}")

        if 'paths' in train_data and 'paths' in test_data:
            check_leakage(train_data['paths'], test_data['paths'], tag=lang)

        train_experiments(lang, args, train_data, test_data)

if __name__ == "__main__": main()
