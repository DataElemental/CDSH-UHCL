"""LaTeX table for the appendix: seed-1 comparison of models trained without / with partly corrupted samples (pixel replacement).
    python make_pixel_table.py > tables/tab_pixel.tex   (reads results_aux/, results_baselines/, results_pixel_heads/)
"""
import json

import numpy as np
import pandas as pd

rows = [("D+CE", "auxD_w0.1", "DCE", "no"), ("D$_c$+CE", "auxDc_w0.1", "DcCE", "yes"),
        ("CE", "blCE", "CE", "no"), ("OE", "blOE", "OE", "no"), ("OE + noisy aug.", "blOEc", "OEc", "yes")]
d = pd.concat([pd.read_csv("results_aux/all_runs.csv"), pd.read_csv("results_baselines/all_runs.csv")])
d = d[d.seed == 1].set_index("experiment")
FR = [0.1, 0.3, 0.5, 0.7]
print(r"\begin{tabular}{llccc cccc c}")
print(r"\toprule")
print(r" & & \multicolumn{3}{c}{clean test set} & \multicolumn{4}{c}{fine-head accuracy, fraction replaced} & conf.\\")
print(r"\cmidrule(lr){3-5}\cmidrule(lr){6-9}")
print(r"Model & noisy training & kNN fine & C10 AUROC & SVHN AUROC & 0.1 & 0.3 & 0.5 & 0.7 & at 0.5\\")
print(r"\midrule")
table = []
for lab, ex, fk, aug in rows:
    r = d.loc[ex + "_cifar100_r18"]
    h = json.load(open(f"results_pixel_heads/{fk}_seed1.json")); f = np.array(h["frac"])
    ix = [int(np.argmin(abs(f - x))) for x in FR]
    cells = [f"{100 * r.knn_fine_acc:.1f}", f"{100 * r.CIFAR10_generic_AUROC:.1f}", f"{100 * r.SVHN_generic_AUROC:.1f}"]
    cells += [f"{100 * h['fine_acc'][i]:.0f}" for i in ix]
    table.append((lab, aug, cells, f"{h['fine_conf'][ix[2]]:.2f}"))
# bold the highest value per metric column (ties at the printed precision); the confidence column is left alone
for j in range(len(table[0][2])):
    top = max(float(t[2][j]) for t in table)
    for t in table:
        if float(t[2][j]) == top:
            t[2][j] = "\\textbf{" + t[2][j] + "}"
for lab, aug, cells, conf in table:
    print(f"{lab} & {aug} & {' & '.join(cells)} & {conf}\\\\")
print(r"\bottomrule")
print(r"\end{tabular}")
