#!/usr/bin/env python3
"""
hierarchical_shap.py — Two-stage hierarchical Permutation SHAP.

Stage 1: Grouped Permutation SHAP
  Each feature group (TD_*, EGE_*, STFT_*) is perturbed as an atomic unit.
  Produces signed group-level SHAP values via permutation sampling with
  antithetic pairs.  One value per group per sample.

Stage 2: Within-group feature-level Permutation SHAP
  For the top-K most important groups from Stage 1, individual features
  within each group are permuted while all other features stay at the
  explain sample's real values (contextual approach).  Produces signed
  feature-level SHAP values within each group.

Output files (in --output_dir/<scenario>_<config>/):
  stage1_group_summary.csv    — group-level aggregated statistics
  stage2_feature_summary.csv  — feature-level statistics within top-K groups
  stage1_sample_shap.npz      — per-sample group SHAP  (with --save_samples)
  stage2_<group>_sample_shap.npz — per-sample feature SHAP (with --save_samples)

Usage:
  # Single run
  python hierarchical_shap.py \\
    --model analysis/models/final_model_en_time+ege.pth \\
    --scenario en --config time+ege

  # Batch run (multiple scenario:model:config triplets)
  python hierarchical_shap.py \\
    --run en:analysis/models/final_model_en_time+ege.pth:time+ege \\
    --run zh:analysis/models/final_model_zh_time+ege.pth:time+ege \\
    --run combined:analysis/models/final_model_combined_all.pth:all

  # source ../DADM/code/shap_env/bin/activate
  python hierarchical_shap.py \
  --run en:../result/models/final_model_en_all.pth:all \
  --run zh:../result/models/final_model_zh_all.pth:all \
  --run combined:../result/models/final_model_combined_all.pth:all \
  --output_dir ../result/hierarchical_shap_all \
  --top_k_groups 6
  --save_samples
  
"""

import os
import argparse
import time
import torch
import numpy as np
import pandas as pd

from presplit_shap_support import (
    DementiaFeatureDatasetCombo,
    DownstreamModelTime,
    filter_features,
    generate_feature_names,
    TD_GROUPS,
    EGE_GROUPS,
    STFT_GROUPS,
)

LANG_FILES = {
    "zh":       ("zh_train.pth", "zh_test.pth"),
    "en":       ("en_train.pth", "en_test.pth"),
    "combined": ("combined_train.pth", "combined_test.pth"),
}

CONFIG_MAP = {
    "all":       {"use_time": True,  "use_ege": True,  "use_stft": True},
    "time+ege":  {"use_time": True,  "use_ege": True,  "use_stft": False},
    "time+stft": {"use_time": True,  "use_ege": False, "use_stft": True},
    "ege+stft":  {"use_time": False, "use_ege": True,  "use_stft": True},
    "time":      {"use_time": True,  "use_ege": False, "use_stft": False},
    "ege":       {"use_time": False, "use_ege": True,  "use_stft": False},
    "stft":      {"use_time": False, "use_ege": False, "use_stft": True},
}


# ── Data helpers ──────────────────────────────────────────────────────────────

def merge_feature_dict(a, b):
    out = {}
    for k in set(a) | set(b):
        if k not in a:
            out[k] = b[k]
            continue
        if k not in b:
            out[k] = a[k]
            continue
        va, vb = a[k], b[k]
        if isinstance(va, dict):
            out[k] = va
        elif isinstance(va, list):
            out[k] = va + vb
        elif torch.is_tensor(va):
            out[k] = torch.cat([va, vb], dim=0)
        elif isinstance(va, np.ndarray):
            out[k] = np.concatenate([va, vb], axis=0)
        else:
            raise TypeError(f"Unsupported type for key '{k}': {type(va)}")
    return out


def feats_to_matrix(feats, cfg):
    """Convert feature dict to (X [N,D], labels [N], feature_names, group_map)."""
    filt, real_cfg = filter_features(feats, cfg.copy())
    ds = DementiaFeatureDatasetCombo(
        filt["time"], filt["egemaps"], filt["stft"], filt["labels"], **real_cfg
    )
    xs, ys = [], []
    for i in range(len(ds)):
        x, y = ds[i]
        x = x.cpu().numpy()
        if x.ndim == 2:
            x = x.mean(axis=0)
        xs.append(x)
        ys.append(y.item())
    X = np.stack(xs)
    labels = np.array(ys)

    dims = {}
    if real_cfg.get("use_time") and filt.get("time"):
        dims["time"] = filt["time"][0].shape[1]
    if real_cfg.get("use_ege") and filt.get("egemaps"):
        dims["ege"] = filt["egemaps"][0].shape[1]
    if real_cfg.get("use_stft") and filt.get("stft"):
        dims["stft"] = filt["stft"][0].shape[1]

    feature_names = generate_feature_names(real_cfg, dims)
    feat_dim = len(feature_names)

    group_map = {}
    offset = 0
    if real_cfg.get("use_time"):
        for g, idx in TD_GROUPS.items():
            valid = [i for i in idx if 0 <= i < feat_dim]
            if valid:
                group_map[f"TD_{g}"] = np.array(valid)
        offset += dims.get("time", 0)
    if real_cfg.get("use_ege"):
        for g, idx in EGE_GROUPS.items():
            shifted = [offset + i for i in idx]
            valid = [i for i in shifted if 0 <= i < feat_dim]
            if valid:
                group_map[f"EGE_{g}"] = np.array(valid)
        offset += dims.get("ege", 0)
    if real_cfg.get("use_stft"):
        for g, idx in STFT_GROUPS.items():
            shifted = [offset + i for i in idx]
            valid = [i for i in shifted if 0 <= i < feat_dim]
            if valid:
                group_map[f"STFT_{g}"] = np.array(valid)

    return X, labels, feature_names, group_map


# ── Model helpers ─────────────────────────────────────────────────────────────

def load_model(model_path, input_dim):
    ckpt = torch.load(model_path, map_location="cpu", weights_only=False)
    config = ckpt.get("config", {})
    hidden_dim = ckpt.get("hidden_dim", config.get("hidden_dim", 256))
    dropout = ckpt.get("dropout", config.get("dropout", 0.6))
    model = DownstreamModelTime(input_dim, hidden_dim=hidden_dim, dropout=dropout)
    missing, unexpected = model.load_state_dict(ckpt["state_dict"], strict=False)
    bad_missing = [k for k in missing if not k.startswith("pool.")]
    if bad_missing:
        raise RuntimeError(f"Unexpected missing keys: {bad_missing}")
    if unexpected:
        raise RuntimeError(f"Unexpected keys: {unexpected}")
    model.eval()
    return model


def make_predict_fn(model):
    """Return numpy-in / numpy-out callable: [N,D] → [N] probabilities."""
    device = next(model.parameters()).device

    def predict(x_np):
        xt = torch.from_numpy(
            np.ascontiguousarray(x_np, dtype=np.float32)
        ).to(device)
        with torch.no_grad():
            logits = model(xt)
            probs = torch.sigmoid(logits).cpu().numpy()
        return probs.reshape(-1)

    return predict


# ── Stage 1: Grouped Permutation SHAP ────────────────────────────────────────

def grouped_permutation_shap(predict_fn, X_explain, background, group_map,
                             n_perms=500, seed=42):
    """
    Signed group-level SHAP via permutation sampling with antithetic pairs.

    For each permutation:
      1. Sample a random background instance z
      2. Start with all features set to z
      3. Walk through the permutation, replacing each group with real values
      4. Record marginal contributions

    Returns (group_names, shap_vals [N_explain, N_groups]).
    """
    group_names = list(group_map.keys())
    n_groups = len(group_names)
    group_indices = [group_map[g] for g in group_names]

    N = X_explain.shape[0]
    N_bg = background.shape[0]

    shap_accum = np.zeros((N, n_groups), dtype=np.float64)
    total_perms = 0
    rng = np.random.default_rng(seed)
    t0 = time.time()

    for perm_i in range(n_perms):
        perm = rng.permutation(n_groups)
        bg_idx = rng.integers(0, N_bg)
        z = background[bg_idx]

        for ordering in [perm, perm[::-1]]:  # antithetic pair
            x_masked = np.tile(z, (N, 1))
            prev_vals = predict_fn(x_masked)

            for pos in range(n_groups):
                g_idx = ordering[pos]
                x_masked[:, group_indices[g_idx]] = X_explain[:, group_indices[g_idx]]
                curr_vals = predict_fn(x_masked)
                shap_accum[:, g_idx] += (curr_vals - prev_vals)
                prev_vals = curr_vals

            total_perms += 1

        if (perm_i + 1) % 100 == 0:
            elapsed = time.time() - t0
            rate = (perm_i + 1) / elapsed
            eta = (n_perms - perm_i - 1) / rate
            print(f"    {perm_i+1}/{n_perms} perms "
                  f"({elapsed:.1f}s elapsed, ~{eta:.0f}s remaining)")

    shap_vals = shap_accum / total_perms
    elapsed = time.time() - t0
    print(f"    Done: {total_perms} effective permutations in {elapsed:.1f}s")

    # Additivity diagnostic: sum(φ_g) should ≈ f(x) - E[f(z)]
    shap_sum = shap_vals.sum(axis=1)
    pred_x = predict_fn(X_explain)
    pred_bg = predict_fn(background).mean()
    expected_diff = pred_x - pred_bg
    err = np.abs(shap_sum - expected_diff).mean()
    print(f"    Additivity: mean|Σφ - (f(x)-E[f(z)])| = {err:.6f}")

    return group_names, shap_vals


# ── Stage 2: Within-group feature Permutation SHAP ───────────────────────────

def within_group_permutation_shap(predict_fn, X_explain, background,
                                  group_indices, n_perms=200, seed=42):
    """
    Signed feature-level SHAP within one group (contextual approach).

    Features outside the group stay at each explain sample's real values.
    Only features inside the group are permuted.  For each permutation a
    random background instance supplies the "absent" values for group features.

    Returns shap_vals [N_explain, D_group].
    """
    D_group = len(group_indices)
    N = X_explain.shape[0]
    N_bg = background.shape[0]

    shap_accum = np.zeros((N, D_group), dtype=np.float64)
    total_perms = 0
    rng = np.random.default_rng(seed)

    for perm_i in range(n_perms):
        perm = rng.permutation(D_group)
        bg_idx = rng.integers(0, N_bg)
        z_group = background[bg_idx, group_indices]

        for ordering in [perm, perm[::-1]]:
            # Start with real values everywhere, but group features from background
            x_masked = X_explain.copy()
            x_masked[:, group_indices] = z_group
            prev_vals = predict_fn(x_masked)

            for pos in range(D_group):
                local_idx = ordering[pos]
                global_idx = group_indices[local_idx]
                x_masked[:, global_idx] = X_explain[:, global_idx]
                curr_vals = predict_fn(x_masked)
                shap_accum[:, local_idx] += (curr_vals - prev_vals)
                prev_vals = curr_vals

            total_perms += 1

    return shap_accum / total_perms


# ── Summary statistics ────────────────────────────────────────────────────────

def summarize_groups(group_names, shap_vals, labels):
    mci = labels == 1
    nc = labels == 0
    rows = []
    for i, g in enumerate(group_names):
        v = shap_vals[:, i]
        r = {
            "group": g,
            "n_features": 0,       # filled in later
            "mean_signed_shap": float(v.mean()),
            "mean_abs_shap": float(np.abs(v).mean()),
            "std_shap": float(v.std()),
            "median_shap": float(np.median(v)),
            "pct_toward_mci": float((v > 0).mean()),
        }
        if mci.any():
            r["mean_shap_mci"] = float(v[mci].mean())
        if nc.any():
            r["mean_shap_nc"] = float(v[nc].mean())
        rows.append(r)
    df = pd.DataFrame(rows)
    df["abs_rank"] = df["mean_abs_shap"].rank(ascending=False).astype(int)
    return df.sort_values("abs_rank").reset_index(drop=True)


def summarize_features(feat_names, shap_vals, labels, group_name):
    mci = labels == 1
    nc = labels == 0
    rows = []
    for i, f in enumerate(feat_names):
        v = shap_vals[:, i]
        r = {
            "group": group_name,
            "feature": f,
            "mean_signed_shap": float(v.mean()),
            "mean_abs_shap": float(np.abs(v).mean()),
            "std_shap": float(v.std()),
            "pct_toward_mci": float((v > 0).mean()),
        }
        if mci.any():
            r["mean_shap_mci"] = float(v[mci].mean())
        if nc.any():
            r["mean_shap_nc"] = float(v[nc].mean())
        rows.append(r)
    df = pd.DataFrame(rows)
    df["abs_rank"] = df["mean_abs_shap"].rank(ascending=False).astype(int)
    return df.sort_values("abs_rank").reset_index(drop=True)


# ── Run one (model, scenario, config) ────────────────────────────────────────

def run_one(model_path, scenario, config_name, feature_dir, output_dir,
            n_perms_s1, n_perms_s2, top_k_groups, seed, split, save_samples):

    cfg = CONFIG_MAP[config_name]
    tag = f"{scenario}_{config_name}"

    print(f"\n{'='*70}")
    print(f"  scenario={scenario}  config={config_name}  split={split}")
    print(f"  model: {model_path}")
    print(f"{'='*70}")

    # ── Load data ──
    """
    tr_name, te_name = LANG_FILES[scenario]
    tr = torch.load(os.path.join(feature_dir, tr_name),
                    map_location="cpu", weights_only=False)
    te = torch.load(os.path.join(feature_dir, te_name),
                    map_location="cpu", weights_only=False)
    """
    if seed is not None:
        tr_name = f"{scenario.lower()}_train.pth"
        te_name = f"{scenario.lower()}_test.pth"
    else:
        tr_name = f"{scenario.lower()}_all.pth"
        te_name = f"{scenario.lower()}_all.pth"

    tr_path = os.path.join(feature_dir, tr_name)
    te_path = os.path.join(feature_dir, te_name)

    if not os.path.exists(te_path):
        print(f"[ERROR] Cannot find test data file: {te_path}")
        return None

    print(f"[INFO] Loading Train Data from: {tr_path}")
    print(f"[INFO] Loading Test Data from: {te_path}")

    tr = torch.load(tr_path, map_location="cpu", weights_only=False)
    te = torch.load(te_path, map_location="cpu", weights_only=False)
    
    if split == "train_bg":
        X_bg, y_bg, feature_names, group_map = feats_to_matrix(tr, cfg)
        X_explain, y_explain, _, _ = feats_to_matrix(te, cfg)
    else:
        merged = merge_feature_dict(tr, te)
        X_all, y_all, feature_names, group_map = feats_to_matrix(merged, cfg)
        rng = np.random.default_rng(seed)
        idx = rng.permutation(len(X_all))
        half = len(idx) // 2
        X_bg, y_bg = X_all[idx[:half]], y_all[idx[:half]]
        X_explain, y_explain = X_all[idx[half:]], y_all[idx[half:]]

    D = X_bg.shape[1]
    n_groups = len(group_map)
    print(f"  Background: {X_bg.shape[0]}  Explain: {X_explain.shape[0]}  "
          f"D={D}  Groups={n_groups}")

    # Fill n_features per group
    group_sizes = {g: len(idx) for g, idx in group_map.items()}

    # ── Load model ──
    model = load_model(model_path, D)
    predict_fn = make_predict_fn(model)

    sample_preds = predict_fn(X_explain[:5])
    print(f"  Sanity check (first 5 P(MCI)): "
          f"{', '.join(f'{p:.3f}' for p in sample_preds)}")

    # ── Stage 1 ──
    print(f"\n[Stage 1] Grouped Permutation SHAP "
          f"({n_perms_s1} perms × 2 antithetic, {n_groups} groups)")
    group_names, group_shap = grouped_permutation_shap(
        predict_fn, X_explain, X_bg, group_map,
        n_perms=n_perms_s1, seed=seed,
    )

    group_df = summarize_groups(group_names, group_shap, y_explain)
    group_df["n_features"] = group_df["group"].map(group_sizes)

    print(f"\n  {'Rank':<5} {'Group':<28} {'|SHAP|':>10} "
          f"{'Signed':>10} {'Dir':>6} {'MCI':>10} {'NC':>10}")
    print(f"  {'-'*5} {'-'*28} {'-'*10} {'-'*10} {'-'*6} {'-'*10} {'-'*10}")
    for _, row in group_df.iterrows():
        d = "→MCI" if row["mean_signed_shap"] > 0 else "→NC"
        mci_val = f"{row.get('mean_shap_mci', float('nan')):+.6f}"
        nc_val = f"{row.get('mean_shap_nc', float('nan')):+.6f}"
        print(f"  {int(row['abs_rank']):<5} {row['group']:<28} "
              f"{row['mean_abs_shap']:10.6f} "
              f"{row['mean_signed_shap']:+10.6f} {d:>6} "
              f"{mci_val:>10} {nc_val:>10}")

    # ── Stage 2 ──
    top_groups = group_df.head(top_k_groups)["group"].tolist()
    print(f"\n[Stage 2] Within-group feature SHAP for top-{len(top_groups)} groups "
          f"({n_perms_s2} perms × 2 antithetic)")

    all_feat_dfs = []
    feat_shap_store = {}

    for gname in top_groups:
        gidx = group_map[gname]
        D_g = len(gidx)
        feat_names_g = [feature_names[i] for i in gidx]
        print(f"\n  Group: {gname} ({D_g} features)")

        feat_shap = within_group_permutation_shap(
            predict_fn, X_explain, X_bg, gidx,
            n_perms=n_perms_s2, seed=seed,
        )

        # --- THE SYNC FIX ---
        # Extract the raw feature values using the SAME indices used for SHAP
        raw_features_g = X_explain[:, gidx]

        feat_df = summarize_features(feat_names_g, feat_shap, y_explain, gname)
        all_feat_dfs.append(feat_df)
        feat_shap_store[gname] = (feat_names_g, feat_shap)

        for _, row in feat_df.head(5).iterrows():
            d = "→MCI" if row["mean_signed_shap"] > 0 else "→NC"
            print(f"    #{int(row['abs_rank']):2d} {row['feature']:<45s} "
                  f"|SHAP|={row['mean_abs_shap']:.6f}  "
                  f"signed={row['mean_signed_shap']:+.6f} ({d})")

    # ── Save outputs ──
    run_dir = os.path.join(output_dir, tag)
    os.makedirs(run_dir, exist_ok=True)

    meta_cols = {
        "scenario": scenario,
        "config": config_name,
        "model": os.path.basename(model_path),
        "split": split,
        "n_perms_s1": n_perms_s1,
        "seed": seed,
    }
    for col, val in reversed(list(meta_cols.items())):
        group_df.insert(0, col, val)

    group_csv = os.path.join(run_dir, "stage1_group_summary.csv")
    group_df.to_csv(group_csv, index=False)
    print(f"\n  Saved: {group_csv}")

    if all_feat_dfs:
        feat_df_all = pd.concat(all_feat_dfs, ignore_index=True)
        for col, val in reversed(list(meta_cols.items())):
            feat_df_all.insert(0, col, val)

        feat_csv = os.path.join(run_dir, "stage2_feature_summary.csv")
        feat_df_all.to_csv(feat_csv, index=False)
        print(f"  Saved: {feat_csv}")

    if save_samples:
        # --- FIXED STAGE 1 SAVE ---
        # Create group-level averages so dimensions match (N, 18)
        group_features = []
        for gname in group_names:
            gidx = group_map[gname]
            group_features.append(X_explain[:, gidx].mean(axis=1))
        X_group_summary = np.stack(group_features, axis=1)

        np.savez_compressed(
            os.path.join(run_dir, "stage1_sample_shap.npz"),
            group_names=np.array(group_names),
            shap_values=group_shap,
            labels=y_explain,
            features=X_group_summary 
        )

        # --- FIXED STAGE 2 SAVE ---
        for gname, (fnames, fshap) in feat_shap_store.items():
            # Correctly slice the features for THIS group
            gidx = group_map[gname]
            raw_features_g = X_explain[:, gidx]

            np.savez_compressed(
                os.path.join(run_dir, f"stage2_{gname}_sample_shap.npz"),
                feature_names=np.array(fnames),
                shap_values=fshap,
                features=raw_features_g,
                labels=y_explain
            )
        print(f"  [SUCCESS] Saved synchronized .npz files for all stages")

    return group_df


# ── CLI ───────────────────────────────────────────────────────────────────────

def main():
    p = argparse.ArgumentParser(
        description="Two-stage hierarchical Permutation SHAP")

    p.add_argument("--model", type=str,
                   help="Path to a single model .pth file")
    p.add_argument("--scenario", type=str,
                   choices=["en", "zh", "combined"])
    p.add_argument("--config", type=str, default="all",
                   choices=list(CONFIG_MAP.keys()))
    p.add_argument("--run", action="append", default=[],
                   help="Batch: scenario:model_path:config (repeatable)")

    p.add_argument(
        "--feature_dir",
        default="../result_presplit_all_examples_preprocessed_hidden256_per_dim/extracted_features",
    )
    p.add_argument(
        "--output_dir",
        default="../result_presplit_all_examples_preprocessed_hidden256_per_dim/hierarchical_shap",
    )
    p.add_argument("--n_perms_s1",  type=int, default=500,
                   help="Permutations for Stage 1 (×2 antithetic)")
    p.add_argument("--n_perms_s2",  type=int, default=200,
                   help="Permutations for Stage 2 (×2 antithetic)")
    p.add_argument("--top_k_groups", type=int, default=5)
    p.add_argument("--seed",        type=int, default=42)
    p.add_argument("--split", choices=["train_bg", "merged"],
                   default="train_bg",
                   help="train_bg: train=background, test=explain (recommended)")
    p.add_argument("--save_samples", action="store_true",
                   help="Save per-sample SHAP values as .npz")

    args = p.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    runs = []
    if args.run:
        for spec in args.run:
            parts = spec.split(":")
            if len(parts) != 3:
                p.error(f"--run expects scenario:model_path:config, got '{spec}'")
            runs.append(dict(scenario=parts[0], model=parts[1], config=parts[2]))
    elif args.model and args.scenario:
        runs.append(dict(scenario=args.scenario, model=args.model,
                         config=args.config))
    else:
        p.error("Provide --model + --scenario, or one or more --run specs")

    all_summaries = []
    for r in runs:
        gs = run_one(
            model_path=r["model"], scenario=r["scenario"],
            config_name=r["config"],
            feature_dir=args.feature_dir, output_dir=args.output_dir,
            n_perms_s1=args.n_perms_s1, n_perms_s2=args.n_perms_s2,
            top_k_groups=args.top_k_groups, seed=args.seed,
            split=args.split, save_samples=args.save_samples,
        )
        all_summaries.append(gs)

    if len(all_summaries) > 1:
        combined = pd.concat(all_summaries, ignore_index=True)
        csv_path = os.path.join(args.output_dir, "all_group_summary.csv")
        combined.to_csv(csv_path, index=False)
        print(f"\n[DONE] Combined group summary → {csv_path}")

    print("\n[DONE] All runs complete.")


if __name__ == "__main__":
    main()
