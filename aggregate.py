"""Aggregate results/all_runs.csv into mean ± std per experiment.

    python aggregate.py            # writes results/summary.csv and results/summary.md
"""
import sys

import pandas as pd

path = sys.argv[1] if len(sys.argv) > 1 else "results/all_runs.csv"
df = pd.read_csv(path)
meta = {"experiment", "seed", "depth", "outlier_dataset", "epochs", "checkpoint", "date", "commit"}
metrics = [c for c in df.columns if c not in meta and pd.api.types.is_numeric_dtype(df[c])]
g = df.groupby("experiment")
mean, std, n = g[metrics].mean(), g[metrics].std(ddof=1), g.size()

summary = pd.DataFrame({"n_seeds": n})
for m in metrics:
    summary[m] = [f"{mean.loc[e, m] * 100:.2f} ± {0 if pd.isna(std.loc[e, m]) else std.loc[e, m] * 100:.2f}"
                  for e in summary.index]
out = path.rsplit("/", 1)[0]
summary.to_csv(f"{out}/summary.csv")
with open(f"{out}/summary.md", "w") as f:
    f.write("Values in %, mean ± std over seeds (std = 0 when n_seeds = 1).\n\n")
    t = summary.T
    f.write("| metric | " + " | ".join(t.columns) + " |\n")
    f.write("|---|" + "---|" * len(t.columns) + "\n")
    for idx, r in t.iterrows():
        f.write(f"| {idx} | " + " | ".join(str(v) for v in r) + " |\n")
print(summary.T.to_string())
