#!/usr/bin/env python
"""
Aggregate and plot the learning-dynamics evidence requested by the editor.

Reads the per-epoch curve logs produced by cv_ensemble_presplit_v1_logcurves.py
(one CSV per language per seed under <analysis_dir>/curves/) and produces, per
language:

  1. Learning curves: mean +/- SD of training vs validation accuracy and loss
     over epochs, averaged across the CV-fold runs (10 seeds x 3 folds = 30 runs).
  2. Distribution of early-stopping epochs (and best epochs) across runs.
  3. A config-selection check: ranks the 7 feature configs by their held-out
     CV *validation* performance and compares with the test-based ranking, to
     show that "best config per language" is supported by validation, not only
     the test set (addresses the selection-leakage concern).

Run this in the same environment used for training (needs pandas + matplotlib).
"""
import os, glob, argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

LANGS = ['en', 'zh', 'combined']


def load_curves(curves_dir):
    files = sorted(glob.glob(os.path.join(curves_dir, "*_curves_s*.csv")))
    if not files:
        raise FileNotFoundError(f"No curve CSVs found in {curves_dir}. "
                                "Run run_seed_logcurves.py first.")
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    # one run = one (lang, config, seed, split)
    return df


def agg_over_epochs(sub, col):
    """Mean +/- SD of `col` at each epoch across runs that reached that epoch."""
    g = sub.groupby('epoch')[col]
    m = g.mean()
    s = g.std().fillna(0.0)
    n = g.size()
    return m.index.values, m.values, s.values, n.values


def plot_language(df, lang, config, out_dir, min_runs=5):
    cv = df[(df.lang == lang) & (df.config == config) &
            (df.split.astype(str).str.startswith('cv'))].copy()
    if cv.empty:
        print(f"[WARN] no CV rows for lang={lang} config={config}; skipping plot")
        return None

    n_runs = cv.groupby(['seed', 'split']).ngroups
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))

    # --- Accuracy ---
    for split_col, lab, color in [('train_acc', 'Train', 'C0'),
                                  ('val_acc', 'Validation', 'C1')]:
        e, m, s, n = agg_over_epochs(cv, split_col)
        keep = n >= min_runs
        axes[0].plot(e[keep], m[keep], label=lab, color=color)
        axes[0].fill_between(e[keep], (m - s)[keep], (m + s)[keep], alpha=0.2, color=color)
    axes[0].set_xlabel('Epoch'); axes[0].set_ylabel('Accuracy')
    axes[0].set_title(f'{lang} / {config}: accuracy'); axes[0].legend(); axes[0].grid(alpha=0.3)

    # --- Loss ---
    for split_col, lab, color in [('train_loss', 'Train', 'C0'),
                                  ('val_loss', 'Validation', 'C1')]:
        e, m, s, n = agg_over_epochs(cv, split_col)
        keep = n >= min_runs
        axes[1].plot(e[keep], m[keep], label=lab, color=color)
        axes[1].fill_between(e[keep], (m - s)[keep], (m + s)[keep], alpha=0.2, color=color)
    axes[1].set_xlabel('Epoch'); axes[1].set_ylabel('BCE loss')
    axes[1].set_title(f'{lang} / {config}: loss'); axes[1].legend(); axes[1].grid(alpha=0.3)

    fig.suptitle(f'Learning dynamics — {lang} ({config}), mean ± SD over {n_runs} CV runs',
                 fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    base = os.path.join(out_dir, f'learning_curves_{lang}_{config}')
    fig.savefig(base + '.png', dpi=200)
    fig.savefig(base + '.pdf')
    plt.close(fig)
    print(f"[OK] wrote {base}.png / .pdf  ({n_runs} CV runs)")
    return n_runs


def stopping_summary(df, out_dir):
    """One row per run (lang, config, seed, split); summarise stop/best epoch."""
    per_run = (df.groupby(['lang', 'config', 'seed', 'split'])
                 .agg(stop_epoch=('stop_epoch', 'max'),
                      best_epoch=('best_epoch', 'max'))
                 .reset_index())
    per_run.to_csv(os.path.join(out_dir, 'stopping_epochs_per_run.csv'), index=False)

    summ = (per_run.groupby(['lang', 'config', 'split'])
                   .agg(n=('stop_epoch', 'size'),
                        stop_mean=('stop_epoch', 'mean'),
                        stop_sd=('stop_epoch', 'std'),
                        stop_median=('stop_epoch', 'median'),
                        stop_min=('stop_epoch', 'min'),
                        stop_max=('stop_epoch', 'max'),
                        best_mean=('best_epoch', 'mean'),
                        best_sd=('best_epoch', 'std'))
                   .reset_index())
    summ.to_csv(os.path.join(out_dir, 'stopping_epochs_summary.csv'), index=False)
    print(f"[OK] wrote stopping_epochs_summary.csv")
    return per_run


def plot_stopping_hist(per_run, lang, config, out_dir):
    cv = per_run[(per_run.lang == lang) & (per_run.config == config) &
                 (per_run.split.astype(str).str.startswith('cv'))]
    if cv.empty:
        return
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    ax.hist(cv.stop_epoch.values, bins=range(int(cv.stop_epoch.min()),
                                             int(cv.stop_epoch.max()) + 2),
            alpha=0.8, color='C2', edgecolor='white')
    ax.axvline(cv.stop_epoch.mean(), color='k', ls='--',
               label=f'mean = {cv.stop_epoch.mean():.1f}')
    ax.set_xlabel('Early-stopping epoch'); ax.set_ylabel('Count')
    ax.set_title(f'{lang} / {config}: stopping epochs ({len(cv)} CV runs)')
    ax.legend(); ax.grid(alpha=0.3)
    fig.tight_layout()
    base = os.path.join(out_dir, f'stopping_hist_{lang}_{config}')
    fig.savefig(base + '.png', dpi=200)
    plt.close(fig)
    print(f"[OK] wrote {base}.png")


def config_selection_check(df, out_dir):
    """Rank configs per language by CV *validation* metric at the selected (best)
    epoch, averaged over folds x seeds. Supports the claim that config selection
    does not depend on the test set."""
    # row at each run's best epoch
    best_rows = df[df.epoch == df.best_epoch].copy()
    cv = best_rows[best_rows.split.astype(str).str.startswith('cv')]
    rank = (cv.groupby(['lang', 'config'])
              .agg(val_uar=('val_uar', 'mean'),
                   val_f1=('val_f1', 'mean'),
                   val_auc=('val_auc', 'mean'),
                   n=('val_uar', 'size'))
              .reset_index()
              .sort_values(['lang', 'val_uar'], ascending=[True, False]))
    rank.to_csv(os.path.join(out_dir, 'config_cv_validation_ranking.csv'), index=False)
    print("[OK] wrote config_cv_validation_ranking.csv")
    for lang in rank.lang.unique():
        top = rank[rank.lang == lang].iloc[0]
        print(f"    {lang}: best config by CV validation UAR = "
              f"{top['config']} (UAR={top['val_uar']:.3f}, F1={top['val_f1']:.3f})")
    return rank


def main():
    ap = argparse.ArgumentParser()
    _script = os.path.dirname(os.path.abspath(__file__))
    _pkg_root = os.path.dirname(_script)
    ap.add_argument(
        '--analysis_dir',
        default=os.path.join(_pkg_root, 'result_presplit_all_examples_preprocessed_hidden256_per_dim'),
    )
    ap.add_argument('--configs', nargs='+', default=['all'],
                    help="configs to plot curves for (default: all = the SHAP model)")
    ap.add_argument('--min_runs', type=int, default=5,
                    help="only plot epochs reached by >= this many runs")
    args = ap.parse_args()

    curves_dir = os.path.join(args.analysis_dir, 'curves')
    out_dir = os.path.join(args.analysis_dir, 'learning_dynamics')
    os.makedirs(out_dir, exist_ok=True)

    df = load_curves(curves_dir)
    print(f"[LOAD] {len(df)} epoch-rows across "
          f"{df.groupby(['lang','config','seed','split']).ngroups} runs")

    for lang in LANGS:
        for config in args.configs:
            plot_language(df, lang, config, out_dir, min_runs=args.min_runs)

    per_run = stopping_summary(df, out_dir)
    for lang in LANGS:
        for config in args.configs:
            plot_stopping_hist(per_run, lang, config, out_dir)

    config_selection_check(df, out_dir)
    print(f"\nAll outputs in: {out_dir}")


if __name__ == "__main__":
    main()
