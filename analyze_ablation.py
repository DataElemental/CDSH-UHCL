"""Ablation tables + seed-matched comparisons from results/all_runs.csv.

    python analyze_ablation.py     # writes results/ablation_table.{md,tex}, results/ablation_paired.md
"""
import numpy as np
import pandas as pd
from scipy import stats

df = pd.read_csv("results/all_runs.csv")
df = df[df.experiment.str.startswith("abl")].copy()
df["cfg"] = df.experiment.str[3]
NAMES = {"A": "A: anchor, +, −", "B": "B: + f−, c−", "C": "C: + OOD", "D": "D: + noise (full)", "E": "E: OOD+noise merged"}
COLS = [("knn_fine_acc", "kNN fine ↑", 1), ("knn_coarse_acc", "kNN coarse ↑", 1),
        ("linear_fine_acc", "Linear fine ↑", 1),
        ("CIFAR10_generic_AUROC", "C10 AUROC ↑", 1), ("CIFAR10_generic_FPR_at_95_OOD_recall", "C10 FPR95 ↓", 1),
        ("SVHN_generic_AUROC", "SVHN AUROC ↑", 1), ("SVHN_generic_FPR_at_95_OOD_recall", "SVHN FPR95 ↓", 1)]

def cell(x):
    return f"{100*x.mean():.1f} ± {100*x.std(ddof=1):.1f}"

rows = []
for c in "ABCDE":
    g = df[df.cfg == c]
    rows.append([NAMES[c], len(g)] + [cell(g[k]) for k, _, _ in COLS])
hdr = ["Config", "n"] + [n for _, n, _ in COLS]
md = "| " + " | ".join(hdr) + " |\n|" + "---|" * len(hdr) + "\n" + "\n".join("| " + " | ".join(map(str, r)) + " |" for r in rows)
open("results/ablation_table.md", "w").write(md + "\n")
tex = "\\begin{tabular}{l" + "c" * (len(hdr) - 1) + "}\n\\toprule\n" + " & ".join(hdr) + " \\\\\n\\midrule\n"
for r in rows:
    tex += " & ".join(str(v).replace("±", "$\\pm$").replace("−", "$-$").replace("↑", "$\\uparrow$").replace("↓", "$\\downarrow$") for v in r) + " \\\\\n"
tex += "\\bottomrule\n\\end{tabular}\n"
open("results/ablation_table.tex", "w").write(tex)
print(md, "\n")

# seed-matched differences (second minus first), in percentage points
PAIRS = [("A", "B", "hierarchy helps?"), ("B", "C", "OOD level (tradeoff)"), ("C", "D", "noise level"),
         ("D", "E", "separate OOD/noise vs merged"), ("B", "D", "full vs hierarchy only"), ("A", "D", "full vs flat")]
out = ["| comparison | metric | mean Δ (pp) | per-seed Δ | paired t p | wins |", "|---|---|---|---|---|---|"]
for a, b, why in PAIRS:
    A = df[df.cfg == a].set_index("seed"); B = df[df.cfg == b].set_index("seed")
    for k, n, _ in COLS:
        d = 100 * (B[k] - A[k]).dropna()
        p = stats.ttest_1samp(d, 0).pvalue if len(d) > 2 and d.std() > 0 else float("nan")
        out.append(f"| {a}→{b} ({why}) | {n} | {d.mean():+.2f} | {', '.join(f'{v:+.1f}' for v in d)} | {p:.3f} | {(d>0).sum()}/{len(d)} |")
open("results/ablation_paired.md", "w").write("\n".join(out) + "\n")
print("\n".join(out))
