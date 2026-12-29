"""Prototype (nearest class mean) accuracy along the pixel-replacement trajectory, all models.

    python plot_pixel_proto.py --dir results_pixel_proto --out figures/pixel_proto.pdf
"""
import argparse
import glob
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--dir", default="results_pixel_proto")
ap.add_argument("--out", default="figures/pixel_proto.pdf")
ap.add_argument("--keys", nargs="*", default=None, help="subset of models (default: all)")
args = ap.parse_args()
STY = {  # key: (label, colour, linestyle, linewidth)
    "A": ("A  flat contrastive", "#BBBBBB", "-", 1.2), "B": ("B  + inlier hierarchy", "#9ECAE1", "-", 1.2),
    "C": ("C  + OOD level", "#F2C14E", "-", 1.2), "E": ("E  merged outlier level", "#E08A5B", "-", 1.2),
    "D": ("D  full UHCL", "#0072B2", "-", 2.2), "Dc": ("D$_c$  D + partly diffused members (1 seed)", "#CC0000", "--", 2.4),
    "D+CE": ("D+CE", "#2B3A67", ":", 1.6), "CE": ("CE baseline", "#8C510A", ":", 1.6),
    "OE": ("OE baseline", "#009E73", ":", 1.6), "SupCon": ("SupCon baseline", "#7B3294", ":", 1.6),
    "Dc+CE": ("D$_c$+CE (noisy tuples, 1 seed)", "#CC0000", "-.", 2.0), "OEc": ("OE + noisy augmentation (1 seed)", "#E377C2", "-.", 2.0)}
fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.6))
for k, (lab, c, ls, lw) in STY.items():
    if args.keys and k not in args.keys:
        continue
    rs = [json.load(open(f)) for f in sorted(glob.glob(f"{args.dir}/{k.replace('+', '')}_seed*.json"))]
    if not rs:
        continue
    x = np.array(rs[0]["frac"])
    for ax, key in zip(axes, ("fine_acc", "coarse_acc")):
        Y = np.stack([r[key] for r in rs])
        ax.plot(x, Y.mean(0), color=c, ls=ls, lw=lw, label=lab)
        if len(rs) > 1:
            ax.fill_between(x, Y.min(0), Y.max(0), color=c, alpha=0.12, lw=0)
for ax, yl, ch in zip(axes, ("Fine accuracy (100 classes)", "Coarse accuracy (20 classes)"), (0.01, 0.05)):
    ax.axhline(ch, color="0.6", lw=0.8, ls=(0, (2, 2)))
    ax.set_xlabel("Fraction of pixels replaced by noise"); ax.set_ylabel(yl)
    ax.set_ylim(0, 0.8)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=3, frameon=False, fontsize=8, title="Model (nearest-class-mean classifier on the embedding)", title_fontsize=8)
fig.tight_layout(rect=(0, 0.22, 1, 1))
fig.savefig(args.out, bbox_inches="tight")
