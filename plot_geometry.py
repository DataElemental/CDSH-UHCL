"""Figures from geometry.py outputs.

    python plot_geometry.py --dir results_geometry --out figures

Expects <dir>/<K>_seed<s>.json/.npz for configs K in A..E (any subset). Writes
  fig_ladder.pdf  : measured anchor-to-role cosine (mean, 5-95% band, mean over seeds) vs row-0 ceilings
  fig_tuple.pdf   : tuple-view similarity matrix of config D (lower triangle: row j, column i<j; mean S_ij vs the per-level ceiling c_j of row j), CIFAR-10 and SVHN tuples
  fig_hist.pdf    : per-role cosine histograms, config A vs D
"""
import argparse
import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROLES = ["f+", "f-", "c-", "ood_c10", "ood_svhn", "noise"]
LABEL = {"f+": "f+", "f-": "f−", "c-": "c−", "ood_c10": "CIFAR-10", "ood_svhn": "SVHN", "noise": "noise"}
CANON = ["anchor", "f+", "f−", "c−", "ood", "noise"]
COLOR = {"mean": "#0072B2", "ceil": "#D55E00"}


def load(dirname, keep="ABCDE"):
    """Only the ablation configurations by default (the appendix variant Dc is measured in the same folder)."""
    runs = {}
    for f in sorted(glob.glob(os.path.join(dirname, "*_seed*.json"))):
        k = os.path.basename(f).split("_seed")[0]
        if k not in keep:
            continue
        runs.setdefault(k, []).append((json.load(open(f)), f[:-5] + ".npz"))
    return runs


def fig_ladder(runs, out):
    ks = sorted(runs)
    fig, axes = plt.subplots(1, len(ks), figsize=(2.6 * len(ks), 3.2), sharey=True, squeeze=False)
    for ax, k in zip(axes[0], ks):
        x = np.arange(len(ROLES))
        for i, r in enumerate(ROLES):
            m = np.mean([d["anchor_view"][r]["mean"] for d, _ in runs[k]])
            lo = np.mean([d["anchor_view"][r]["q05"] for d, _ in runs[k]])
            hi = np.mean([d["anchor_view"][r]["q95"] for d, _ in runs[k]])
            ax.vlines(i, lo, hi, color=COLOR["mean"], lw=2, alpha=0.35)
            ax.plot(i, m, "o", color=COLOR["mean"], ms=5)
            c = runs[k][0][0]["anchor_view"][r]["ceiling"]
            if c is not None:
                ax.hlines(c, i - 0.3, i + 0.3, color=COLOR["ceil"], lw=1.6, ls="--")
        ax.axhline(0, color="0.7", lw=0.6)
        ax.set_xticks(x)
        ax.set_xticklabels([LABEL[r] for r in ROLES], rotation=45, ha="right", fontsize=8)
        ax.set_title(f"{k}  ({len(runs[k])} seed{'s' if len(runs[k]) > 1 else ''})", fontsize=9)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0][0].set_ylabel("cosine to anchor")
    axes[0][-1].plot([], [], "o", color=COLOR["mean"], label="mean (bar: 5–95%)")
    axes[0][-1].plot([], [], "--", color=COLOR["ceil"], label="ceiling $1-\\sum\\alpha$")
    axes[0][-1].legend(fontsize=7, frameon=False, loc="lower left")
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def fig_tuple(runs, out, k="D"):
    if k not in runs:
        return
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.4))
    for ax, name in zip(axes, ("c10", "svhn")):
        M = np.mean([np.array(d["tuple_view"][name]["mean"], dtype=float) for d, _ in runs[k]], axis=0)
        C = np.array(runs[k][0][0]["tuple_view"][name]["ceiling"], dtype=float)
        # per-level ceiling c_j = c_0j holds for every pair (i, j), i<j: use the anchor-column value for the whole row
        C = np.repeat(C[0:1, :], 6, axis=0)
        # lower triangle: row j, column i<j holds S_ij (the pair of an earlier and a later level)
        shown = np.where(np.tril(np.ones_like(M), -1) > 0, M.T, np.nan)
        im = ax.imshow(shown, cmap="Blues", vmin=-0.6, vmax=1.0)
        for j in range(6):
            for i in range(j):
                c = "" if np.isnan(C[i, j]) else f"\n≤{C[i, j]:.2f}"
                ax.text(i, j, f"{M[i, j]:.2f}{c}", ha="center", va="center", fontsize=7,
                        color="white" if M[i, j] > 0.55 else "black")
        ax.set_xticks(range(6)); ax.set_yticks(range(6))
        ax.set_xticklabels(CANON, rotation=45, ha="right", fontsize=8)
        ax.set_yticklabels(CANON, fontsize=8)
        ax.set_title(f"{k}: tuples with {'CIFAR-10' if name == 'c10' else 'SVHN'} as OOD", fontsize=9)
    fig.colorbar(im, ax=axes, shrink=0.8, label="mean $S_{ij}$")
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def fig_hist(runs, out, ks=("A", "D")):
    ks = [k for k in ks if k in runs]
    if not ks:
        return
    fig, axes = plt.subplots(1, len(ks), figsize=(3.6 * len(ks), 3), sharey=True, squeeze=False)
    cols = ["#0072B2", "#56B4E9", "#009E73", "#E69F00", "#CC79A7", "#D55E00"]
    for ax, k in zip(axes[0], ks):
        raw = np.load(runs[k][0][1])
        for r, c in zip(ROLES, cols):
            ax.hist(raw[r], bins=60, range=(-1, 1), histtype="step", color=c, lw=1.4, label=LABEL[r], density=True)
        ax.set_title(k, fontsize=9)
        ax.set_xlabel("cosine to anchor")
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0][0].set_ylabel("density")
    axes[0][-1].legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--dir", default="results_geometry")
    p.add_argument("--out", default="figures")
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    runs = load(a.dir)
    fig_ladder(runs, os.path.join(a.out, "fig_ladder.pdf"))
    fig_tuple(runs, os.path.join(a.out, "fig_tuple.pdf"))
    if all(os.path.exists(r[1]) for v in runs.values() for r in v):   # histograms need the raw .npz (not in results_csv/)
        fig_hist(runs, os.path.join(a.out, "fig_hist.pdf"))
    print("wrote figures for", sorted(runs))
