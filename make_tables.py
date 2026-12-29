"""Build the LaTeX result tables from saved results.

    python make_tables.py [--out DIR (default paper/tables)] [--csv-dir results_csv]

Reads results/all_runs.csv (ID metrics of the A-E ablation), results_unseen/all_runs.csv (classifier-free OOD scores of
the A-E checkpoints and the CIFAR-10-only retrains), results_geometry/*.json and, when present,
results_baselines/all_runs.csv. Writes tab_ablation.tex, tab_exposure.tex, tab_geometry.tex, tab_baselines.tex and
results/paired_labelfree.md. Values are mean ± std over seeds, in percent.
"""
import argparse
import glob
import json
import os

import numpy as np
import pandas as pd
from scipy import stats

ap = argparse.ArgumentParser()
ap.add_argument("--out", default="paper/tables")
ap.add_argument("--csv-dir", default=None, help="read the per-run CSVs (results_csv/results_*_all_runs.csv) and results_csv/geometry "
                "instead of the results*/ folders written by the run scripts")
args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)


def RP(path):
    """results/all_runs.csv -> <csv-dir>/results_all_runs.csv ; results_geometry -> <csv-dir>/geometry"""
    if not args.csv_dir:
        return path
    if path == "results_geometry":
        return os.path.join(args.csv_dir, "geometry")
    return os.path.join(args.csv_dir, path.replace("/all_runs.csv", "_all_runs.csv"))


TEX = lambda s: (s.replace("±", "$\\pm$").replace("−", "$-$").replace("↑", "$\\uparrow$").replace("↓", "$\\downarrow$")
                 .replace("†", "\\textsuperscript{$\\dagger$}"))


def ms(x, d=1, scale=100):
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    if len(x) == 0:
        return "--"
    return f"{scale * x.mean():.{d}f} ± {scale * (x.std(ddof=1) if len(x) > 1 else 0):.{d}f}"


def bold_best(rows, best):
    """Bold the best mean per column. best[j] is 'max', 'min' or None (column left alone). Ties at the printed
    precision are all bolded; a dagger mark stays outside the bold."""
    rows = [list(r) for r in rows]
    for j, how in enumerate(best or ()):
        if how is None:
            continue
        vals = {}
        for i, r in enumerate(rows):
            head = r[j].split("±")[0].strip()
            try:
                vals[i] = float(head)
            except ValueError:
                pass
        if not vals:
            continue
        target = (max if how == "max" else min)(vals.values())
        for i, v in vals.items():
            if v == target:
                cell, sep, suffix = rows[i][j].partition(DIFF)  # a change annotation after DIFF is not bolded
                mark = "†" if cell.endswith("†") else ""
                rows[i][j] = "\\textbf{" + cell[:len(cell) - len(mark)].strip() + "}" + mark + sep + suffix
    return rows


def write(name, header, rows, colspec, rules=(), best=None):
    rows = bold_best(rows, best)
    lines = ["\\begin{tabular}{" + colspec + "}", "\\toprule", " & ".join(header) + " \\\\", "\\midrule"]
    for i, r in enumerate(rows):
        if i in rules:
            lines.append("\\midrule")
        lines.append(" & ".join(r) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", ""]
    open(os.path.join(args.out, name), "w").write(TEX("\n".join(lines)).replace(DIFF, " "))


DIFF = "@@"  # separates a value from its change annotation (see delta)


def delta(new, start, higher_better):
    """Signed change of the seed mean (percentage points) from the starting model, green if better, red if worse."""
    d = 100 * (np.nanmean(np.asarray(new, dtype=float)) - np.nanmean(np.asarray(start, dtype=float)))
    good = (d > 0) == higher_better
    col = "ForestGreen" if good else "BrickRed"
    if round(d, 1) == 0:
        col = "gray"
    return DIFF + f"{{\\scriptsize\\textcolor{{{col}}}{{({'+' if d >= 0 else '−'}{abs(d):.1f})}}}}"


NAMES = {"A": "A", "B": "B", "C": "C", "D": "D", "E": "E"}
abl = pd.read_csv(RP("results/all_runs.csv"))
abl = abl[abl.experiment.str.startswith("abl")].copy()
abl = abl[abl.experiment.str.match(r"^abl[A-E]_")].copy()   # skip variants such as ablDc (appendix experiment)
abl["cfg"] = abl.experiment.str[3]
un = pd.read_csv(RP("results_unseen/all_runs.csv"))
ev = un[un.experiment.str.startswith("eval")].copy()
ev["cfg"] = ev.experiment.str[4]
ev = ev[ev.experiment.str.endswith("probecifar10")]  # classifier-free scores do not depend on the probe set
rt = un[un.experiment.str.startswith("unseen")].copy()
rt["cfg"] = rt.experiment.str[6]

# ---- Table 1: ID structure of the ablation ---------------------------------------------------------
rows = []
for c in "ABCDE":
    g = abl[abl.cfg == c]
    rows.append([c] + [ms(g[k]) for k in ("knn_fine_acc", "knn_coarse_acc", "linear_fine_acc", "linear_coarse_acc")])
write("tab_ablation.tex", ["Config", "kNN fine", "kNN coarse", "Linear fine", "Linear coarse"], rows, "lcccc",
      best=(None, "max", "max", "max", "max"))

# ---- Table 2: exposure (seen / unseen), classifier-free scores --------------------------------------------
NOISE_SEEN = {"A": False, "B": False, "C": False, "D": True, "E": True}
OOD_SEEN = {"A": False, "B": False, "C": True, "D": True, "E": True}
spec = [("A", "none", ev, False), ("B", "none", ev, False),
        ("C", "C10+SVHN", ev, True), ("D", "C10+SVHN", ev, True), ("E", "C10+SVHN", ev, True),
        ("C", "C10 only", rt, True), ("D", "C10 only", rt, True), ("E", "C10 only", rt, True)]
rows = []
for c, exp_name, df, has_ood in spec:
    g = df[df.cfg == c]
    c10_seen = has_ood
    sv_seen = has_ood and exp_name == "C10+SVHN"
    noise_seen = NOISE_SEEN[c]
    mark = lambda seen: "" if seen else "†"
    rows.append([c, exp_name,
                 ms(abl[abl.cfg == c].knn_fine_acc) if df is ev else ms(g.knn_fine_acc),
                 ms(g.CIFAR10_proto_AUROC) + mark(c10_seen), ms(g.CIFAR10_proto_FPR_at_95_OOD_recall) + mark(c10_seen),
                 ms(g.SVHN_proto_AUROC) + mark(sv_seen), ms(g.SVHN_proto_FPR_at_95_OOD_recall) + mark(sv_seen),
                 ms(g.noise_prototype_AUROC) + mark(noise_seen)])
write("tab_exposure.tex",
      ["Config", "Outliers in training", "kNN fine", "C10 AUROC", "C10 FPR95", "SVHN AUROC", "SVHN FPR95", "Noise AUROC"],
      rows, "llcccccc", rules=(2, 5), best=(None, None, "max", "max", "min", "max", "min", "max"))

# ---- paired classifier-free comparisons ---------------------------------------------------------------------
M = {"CIFAR10_proto_AUROC": "C10 AUROC", "SVHN_proto_AUROC": "SVHN AUROC", "noise_prototype_AUROC": "noise AUROC",
     "CIFAR10_proto_FPR_at_95_OOD_recall": "C10 FPR95", "SVHN_proto_FPR_at_95_OOD_recall": "SVHN FPR95"}
out = ["| comparison | metric | mean Δ (pp) | per-seed Δ | paired t p |", "|---|---|---|---|---|"]
for a, b in (("A", "B"), ("B", "C"), ("C", "D"), ("D", "E"), ("B", "D"), ("A", "D")):
    A = ev[ev.cfg == a].set_index("seed"); B = ev[ev.cfg == b].set_index("seed")
    for k, n in M.items():
        d = 100 * (B[k] - A[k]).dropna()
        p = stats.ttest_1samp(d, 0).pvalue if len(d) > 2 and d.std() > 0 else float("nan")
        out.append(f"| {a}→{b} | {n} | {d.mean():+.2f} | {', '.join(f'{v:+.1f}' for v in d)} | {p:.3f} |")
for c in "CDE":  # unseen SVHN: retrain with C10 only vs checkpoint trained on both
    A = ev[ev.cfg == c].set_index("seed"); B = rt[rt.cfg == c].set_index("seed")
    for k in ("SVHN_proto_AUROC", "CIFAR10_proto_AUROC"):
        d = 100 * (B[k] - A[k]).dropna()
        out.append(f"| {c}: both→C10-only | {M[k]} | {d.mean():+.2f} | {', '.join(f'{v:+.1f}' for v in d)} | |")
for c in "CDE":  # unseen SVHN vs no exposure (B)
    d = 100 * (rt[rt.cfg == c].set_index("seed").SVHN_proto_AUROC - ev[ev.cfg == "B"].set_index("seed").SVHN_proto_AUROC)
    out.append(f"| B→{c}(C10-only) unseen SVHN | SVHN AUROC | {d.mean():+.2f} | {', '.join(f'{v:+.1f}' for v in d)} | |")
open(os.path.join(args.out, "paired_labelfree.md") if args.csv_dir else "results/paired_labelfree.md", "w").write("\n".join(out) + "\n")
print("\n".join(out))

# ---- Table 3: geometry ------------------------------------------------------------------------------------
ROLES = ["f+", "f-", "c-", "ood_c10", "ood_svhn", "noise"]
rows = []
tup = {}
ceil = None
for c in "ABCDE":
    js = [json.load(open(f)) for f in sorted(glob.glob(f"{RP('results_geometry')}/{c}_seed*.json"))]
    rows.append([c] + [f"{np.mean([j['anchor_view'][r]['mean'] for j in js]):+.2f}".replace("-", "−") for r in ROLES])
    tup[c] = np.mean([np.array(j["tuple_view"]["c10"]["mean"]) for j in js], axis=0)
    if c == "D":
        ceil = [js[0]["anchor_view"][r]["ceiling"] for r in ROLES]
rows.append(["Ceiling (D)"] + [f"{x:.2f}" for x in ceil])
write("tab_geometry.tex", ["Config", "f$+$", "f$-$", "c$-$", "C10", "SVHN", "noise"], rows, "lcccccc", rules=(5,))
print("S_ood,noise (c10 tuples) by config:", {c: round(float(tup[c][4, 5]), 3) for c in tup})
print("S_noise-direction R:", {c: round(float(np.mean([json.load(open(f))['noise_dir']['mean_resultant_length']
      for f in glob.glob(f"{RP('results_geometry')}/{c}_seed*.json")])), 3) for c in "ABCDE"})

# ---- Table 4: baselines (when available) --------------------------------------------------------------------
bp = RP("results_baselines/all_runs.csv")
rows = []
if os.path.exists(bp):
    bl = pd.read_csv(bp)
    bl = bl[~bl.experiment.str.startswith("smoke")]
    d_all = ev[ev.cfg == "D"]
    def add(label, outl, g, score_c10, score_sv, score_no, acc, seen_sv):
        seen_c10 = outl != "none"; seen_no = outl != "none"; mk = lambda seen: "" if seen else "\u2020"
        if len(g) == 0:
            return
        rows.append([label, outl, ms(g[acc]) if acc in g else "--", (ms(g[score_c10]) + mk(seen_c10)) if score_c10 in g else "--",
                     (ms(g[score_sv]) + ("" if seen_sv else "†")) if score_sv in g else "--",
                     (ms(g[score_no]) + mk(seen_no)) if score_no in g else "--", str(len(g))])
    for name, exp_names, outl, seen in (("CE", ["blCE_cifar100_r18"], "none", False),
                                        ("OE", ["blOE_cifar100_r18"], "C10+SVHN", True),
                                        ("OE", ["blOE_c10_cifar100_r18"], "C10 only", False)):
        g = bl[bl.experiment.isin(exp_names)]
        for s in ("msp", "energy"):
            add(f"{name} ({s.upper() if s == 'msp' else 'energy'})", outl, g, f"CIFAR10_{s}_AUROC", f"SVHN_{s}_AUROC",
                f"noise_{s}_AUROC", "native_fine_acc", seen)
    for name, exp_names, outl, seen in (("SupCon + outliers", ["blSupCon_cifar100_r18"], "C10+SVHN", True),
                                        ("SupCon + outliers", ["blSupCon_c10_cifar100_r18"], "C10 only", False),
                                        ("CE", ["blCE_cifar100_r18"], "none", False),
                                        ("OE", ["blOE_cifar100_r18"], "C10+SVHN", True),
                                        ("OE", ["blOE_c10_cifar100_r18"], "C10 only", False)):
        g = bl[bl.experiment.isin(exp_names)]
        add(f"{name} (prototype)", outl, g, "CIFAR10_proto_AUROC", "SVHN_proto_AUROC", "noise_prototype_AUROC",
            "knn_fine_acc", seen)
    for outl, df in (("C10+SVHN", ev), ("C10 only", rt)):
        g = df[df.cfg == "D"]
        g = g.assign(knn_fine_acc=abl[abl.cfg == "D"].set_index("seed").knn_fine_acc.reindex(g.seed).values) if outl == "C10+SVHN" else g
        add("UHCL (ours), D (prototype)", outl, g, "CIFAR10_proto_AUROC", "SVHN_proto_AUROC", "noise_prototype_AUROC",
            "knn_fine_acc", outl == "C10+SVHN")
    ap_ = RP("results_aux/all_runs.csv")  # UHCL (D) with an auxiliary CE on the fine and coarse heads
    if os.path.exists(ap_):
        aux = pd.read_csv(ap_)
        for w in (0.1, 1.0):
            g = aux[aux.experiment == f"auxD_w{w}_cifar100_r18"]
            add(f"UHCL (ours), D + CE, $w={w}$ (prototype)", "C10+SVHN", g, "CIFAR10_proto_AUROC", "SVHN_proto_AUROC",
                "noise_prototype_AUROC", "knn_fine_acc", True)
write("tab_baselines.tex", ["Method (score)", "Outliers", "ID acc.", "C10 AUROC", "SVHN AUROC", "Noise AUROC", "n"],
      rows or [["pending", "", "", "", "", "", ""]], "llccccc",
      best=(None, None, "max", "max", "max", None, None))  # noise AUROC saturated (100.0 in 10 rows): not bolded
print(f"baselines rows: {len(rows)}")

# ---- Table 5: adaptation (C10-only checkpoint -> one epoch on SVHN) ---------------------------------------------
ad = pd.read_csv(RP("results_adapt/all_runs.csv"))
ad["cfg"] = ad.experiment.str[5]
ad["mode"] = ad.experiment.str.split("_").str[1]
rows = []
for c in "CDE":
    for label, g in ((r"C10 only (start)", rt[rt.cfg == c]), (r"+ 1 ep. SVHN only", ad[(ad.cfg == c) & (ad["mode"] == "sep")]),
                     (r"+ 1 ep. C10+SVHN", ad[(ad.cfg == c) & (ad["mode"] == "joint")]),
                     (r"C10+SVHN from scratch", ev[ev.cfg == c])):
        acc = abl[abl.cfg == c].knn_fine_acc if label.endswith("scratch") else g.knn_fine_acc
        cells = [ms(acc), ms(g.CIFAR10_proto_AUROC), ms(g.SVHN_proto_AUROC), ms(g.SVHN_proto_FPR_at_95_OOD_recall)]
        if label.startswith("+"):  # change from the starting (C10-only) model of the same config
            s = rt[rt.cfg == c]
            cells = [cells[0] + delta(acc, s.knn_fine_acc, True),
                     cells[1] + delta(g.CIFAR10_proto_AUROC, s.CIFAR10_proto_AUROC, True),
                     cells[2] + delta(g.SVHN_proto_AUROC, s.SVHN_proto_AUROC, True),
                     cells[3] + delta(g.SVHN_proto_FPR_at_95_OOD_recall, s.SVHN_proto_FPR_at_95_OOD_recall, False)]
        rows.append([c, label] + cells + [str(len(g))])
write("tab_adapt.tex", ["Config", "Model", "kNN fine", "C10 AUROC", "SVHN AUROC", "SVHN FPR95", "n"], rows, "llccccc",
      rules=(4, 8), best=(None, None, "max", "max", "max", "min", None))

# ---- Table 5b: the same adaptation protocol for the baselines (OE, SupCon) ---------------------------------------
ab = pd.read_csv(RP("results_adapt_bl/all_runs.csv"))
P = ("knn_fine_acc", "CIFAR10_proto_AUROC", "SVHN_proto_AUROC", "SVHN_proto_FPR_at_95_OOD_recall")
EN = ("native_fine_acc", "CIFAR10_energy_AUROC", "SVHN_energy_AUROC", "SVHN_energy_FPR95")


def blk(method, cols, start, sep, joint, scratch):
    out = []
    for stage, g in (("C10 only (start)", start), ("+ 1 ep. SVHN only", sep), ("+ 1 ep. C10+SVHN", joint),
                     ("C10+SVHN from scratch", scratch)):
        cells = [ms(g[c]) for c in cols]
        if stage.startswith("+"):  # change from the starting (C10-only) model of the same method
            cells = [x + delta(g[c], start[c], "FPR" not in c) for x, c in zip(cells, cols)]
        out.append([method, stage] + cells + [str(len(g))])
    return out


bx = lambda n: bl[bl.experiment == n]
ax = lambda n: ab[ab.experiment == n]
d_scratch = ev[ev.cfg == "D"].copy()
d_scratch["knn_fine_acc"] = abl[abl.cfg == "D"].set_index("seed").knn_fine_acc.reindex(d_scratch.seed).values
rows = blk("UHCL (ours), D, prototype", P, rt[rt.cfg == "D"], ad[(ad.cfg == "D") & (ad["mode"] == "sep")],
           ad[(ad.cfg == "D") & (ad["mode"] == "joint")], d_scratch)
rows += blk("OE, energy (classifier head)", EN, bx("blOE_c10_cifar100_r18"), ax("adaptbl_oe_sep_cifar100_r18"),
            ax("adaptbl_oe_joint_cifar100_r18"), bx("blOE_cifar100_r18"))
rows += blk("OE, prototype", P, bx("blOE_c10_cifar100_r18"), ax("adaptbl_oe_sep_cifar100_r18"),
            ax("adaptbl_oe_joint_cifar100_r18"), bx("blOE_cifar100_r18"))
rows += blk("SupCon + outliers, prototype", P, bx("blSupCon_c10_cifar100_r18"), ax("adaptbl_supcon_sep_cifar100_r18"),
            ax("adaptbl_supcon_joint_cifar100_r18"), bx("blSupCon_cifar100_r18"))
write("tab_adapt_bl.tex", ["Method (score)", "Model", "ID acc.", "C10 AUROC", "SVHN AUROC", "SVHN FPR95", "n"], rows, "llccccc",
      rules=(4, 8, 12), best=(None, None, "max", "max", "max", "min", None))

# ---- Table 6: flat CIFAR-100, SVHN as the only outlier source ----------------------------------------------------
fl = pd.read_csv(RP("results_flat/all_runs.csv"))
rows = []
for name, label in (("flatD_cifar100_r18", "UHCL (ours), flat D"), ("flatDCE_cifar100_r18", "UHCL (ours), flat D + CE ($w=0.1$)")):
    g = fl[fl.experiment == name]
    rows.append([label, ms(g.knn_fine_acc), ms(g.linear_fine_acc), ms(g.SVHN_proto_AUROC), ms(g.SVHN_proto_FPR_at_95_OOD_recall),
                 ms(g.SVHN_knn_AUROC), str(len(g))])
g = bl[bl.experiment == "blCE_cifar100_r18"]
rows.append(["CE, no outliers (MSP)" + "\\textsuperscript{$\\dagger$}", ms(g.native_fine_acc), ms(g.linear_fine_acc), ms(g.SVHN_msp_AUROC),
             ms(g.SVHN_msp_FPR95), "--", str(len(g))])
rows.append(["CE, no outliers (energy)" + "\\textsuperscript{$\\dagger$}", ms(g.native_fine_acc), ms(g.linear_fine_acc),
             ms(g.SVHN_energy_AUROC), ms(g.SVHN_energy_FPR95), "--", str(len(g))])
write("tab_flat.tex", ["Method", "kNN fine", "Linear fine", "SVHN AUROC", "SVHN FPR95", "SVHN kNN AUROC", "n"], rows, "lcccccc",
      rules=(2,), best=(None, "max", "max", "max", "min", "max", None))
