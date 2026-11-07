"""Noise-trajectory figure averaged over seeds (bands = min/max over seeds).

    python plot_trajectory.py --out figures/trajectory.pdf
Left: cosine between the embedding of the corrupted image and of its clean version.
Right: post-hoc probe probability of the noise class.
"""
import argparse
import glob

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--out", default="figures/trajectory.pdf")
args = ap.parse_args()
COL = {"A": "#999999", "B": "#56B4E9", "C": "#E69F00", "D": "#0072B2", "E": "#D55E00"}
fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9))
for k in "ABCDE":
    ds = [pd.read_csv(f) for f in sorted(glob.glob(f"results/abl{k}_cifar100_r18/seed*/auxiliary/noise_trajectory.csv"))]
    x = 1 - ds[0].alpha_bar.values
    for ax, col in zip(axes, ("mean_clean_cosine_similarity", "mean_p_noise")):
        Y = np.stack([d[col].values for d in ds])
        ax.plot(x, Y.mean(0), color=COL[k], lw=1.6, label=k)
        ax.fill_between(x, Y.min(0), Y.max(0), color=COL[k], alpha=0.18, lw=0)
axes[0].set_ylabel("cosine to clean embedding")
axes[1].set_ylabel("probe $P(\\mathrm{noise})$")
for ax in axes:
    ax.set_xlabel("noise power share $1-\\bar\\alpha$")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
axes[0].axhline(0, color="0.8", lw=0.6)
axes[0].legend(frameon=False, fontsize=8, ncol=5, loc="upper center", bbox_to_anchor=(1.1, 1.22))
fig.tight_layout()
fig.savefig(args.out, bbox_inches="tight")
