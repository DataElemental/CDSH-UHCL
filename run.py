"""Command-line runner: train and/or evaluate one UHCL run.

Examples
    python run.py --config configs/base.json --seed 1
    python run.py --config configs/base.json --seed 1 --eval-only \
        --set resume_ckpt_path=./content/checkpoints/cifar100_r18_both_seed1_last.pth
    python run.py --config configs/base.json --set epochs=2 experiment_name=smoke

Each run writes results/<experiment_name>/seed<seed>/ with config.json,
env.json, train_history.csv, manuscript_results.json, auxiliary/ and appends
one flat row to results/all_runs.csv.
"""
import argparse
import csv
import datetime
import json
import os
import platform
import subprocess

import torch

from uhcl.common import set_seed
from uhcl.evaluate import evaluate_manuscript, load_checkpoint_for_evaluation
from uhcl.report import (
    plot_embedding_spaces, plot_noise_trajectory, run_noise_trajectory_evaluation,
    save_manuscript_results, save_noise_trajectory_results,
)
from uhcl.train import train


def parse_value(v):
    """Parse a --set VALUE: JSON if possible (numbers, bools, lists, null), else the raw string."""
    try:
        return json.loads(v)
    except json.JSONDecodeError:
        return v


def git_info():
    """Commit hash and dirty flag of the working tree, recorded with every run."""
    def run(*a):
        try:
            return subprocess.check_output(a, stderr=subprocess.DEVNULL, text=True).strip()
        except Exception:
            return None
    return {"commit": run("git", "rev-parse", "HEAD"),
            "dirty": bool(run("git", "status", "--porcelain", "--", "uhcl", "run.py", "configs"))}


from uhcl.loss import level_margins


def flatten(results):
    """One row of headline metrics for all_runs.csv from the nested evaluation dict (column names: <set>_<score>_<metric>).
    The "label_free_*" keys are the classifier-free scores of the paper (columns *_proto_*, *_knn_*)."""
    row = {}
    for k, m in results.get("representation", {}).items():
        row[f"{k}_acc"] = m["accuracy"]
    for ds, d in results.get("ood", {}).items():
        for score, tag in (("generic_ood_score", "generic"),
                           ("specific_outlier_probability_score", "specific"),
                           ("label_free_prototype", "proto"), ("label_free_knn", "knn")):
            if score not in d:
                continue
            for metric, val in d[score].items():
                if metric.startswith("threshold"):
                    continue
                row[f"{ds}_{tag}_{metric}"] = val
        row[f"{ds}_seen_by_backbone"] = d.get("seen_during_backbone_training")
        row[f"{ds}_seen_by_probe"] = d.get("seen_during_probe_training")
    for ds, m in results.get("three_class", {}).items():
        row[f"{ds}_3class_acc"] = m["accuracy"]
        row[f"{ds}_3class_f1"] = m["f1_macro"]
    for tag, m in results.get("noise_label_free", {}).items():
        row[f"noise_{tag}_AUROC"] = m["AUROC"]
    for ds, m in results.get("noise", {}).items():
        row[f"{ds}_noise_AUROC"] = m["AUROC"]
    return row


def append_run_row(path, row):
    """Append a run to all_runs.csv, widening the header if the row has new columns."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    rows = []
    if os.path.exists(path):
        with open(path, newline="") as f:
            rows = list(csv.DictReader(f))
    rows.append(row)
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def main():
    """CLI: train (unless --eval-only) and evaluate one configuration for one seed; results go to <results_dir>/<experiment>/seed<k>/."""
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/base.json")
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--set", nargs="*", action="extend", default=[], metavar="KEY=VALUE")
    p.add_argument("--eval-only", action="store_true",
                   help="skip training; evaluate cfg['resume_ckpt_path']")
    args = p.parse_args()

    cfg = json.load(open(args.config))
    for kv in args.set:
        k, v = kv.split("=", 1)
        cfg[k] = parse_value(v)
    if args.seed is not None:
        cfg["seed"] = args.seed
    cfg["device"] = "cuda" if torch.cuda.is_available() else "cpu"

    base_name = cfg["experiment_name"]
    cfg["experiment_name"] = f"{base_name}_seed{cfg['seed']}"
    out_dir = os.path.join(cfg["results_dir"], base_name, f"seed{cfg['seed']}")
    os.makedirs(out_dir, exist_ok=True)
    set_seed(cfg["seed"])

    env = {"date": datetime.datetime.now().isoformat(timespec="seconds"),
           "torch": torch.__version__, "python": platform.python_version(),
           "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
           **git_info()}
    json.dump(cfg, open(os.path.join(out_dir, "config.json"), "w"), indent=2)
    json.dump(env, open(os.path.join(out_dir, "env.json"), "w"), indent=2)

    out = None
    if args.eval_only:
        ckpt = cfg["resume_ckpt_path"]
        if not ckpt:
            raise SystemExit("--eval-only needs --set resume_ckpt_path=...")
    else:
        out = train(cfg)
        ckpt = out["checkpoint"]
        with open(os.path.join(out_dir, "train_history.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["epoch", "uhcl_loss", "aux_loss", "lr"])
            w.writeheader()
            w.writerows(out["history"])

    exp = load_checkpoint_for_evaluation(cfg, ckpt)
    results = evaluate_manuscript(cfg, exp)
    save_manuscript_results(results, out_dir)

    aux = os.path.join(out_dir, "auxiliary")
    if cfg.get("run_noise_trajectory", True):
        traj = run_noise_trajectory_evaluation(cfg, exp)
        save_noise_trajectory_results(traj, aux)
        plot_noise_trajectory(traj, aux)
    if cfg.get("run_embedding_plots", False):
        plot_embedding_spaces(cfg, exp, out_dir, method="tsne",
                              seed=cfg.get("noise_trajectory_seed", 42))

    row = {"experiment": base_name, "seed": cfg["seed"], "depth": cfg["depth"],
           "outlier_dataset": cfg["outlier_dataset"], "epochs": cfg["epochs"],
           "roles": "|".join(exp["roles"]),
           "margins": "|".join(f"{a:.4g}" for a in level_margins(
               exp["roles"], cfg["alpha"], cfg["alpha_decay"], cfg.get("margin_mode", "position"), cfg.get("margin_budget", 1.0)).values()),
           "noise_type": cfg.get("noise_type", "uniform"),
           "probe_ood": cfg.get("probe_ood", cfg["outlier_dataset"]),
           "backbone_outliers": cfg["outlier_dataset"],
           "final_train_loss": (out["history"][-1]["uhcl_loss"] if out else None),
           "checkpoint": ckpt, "date": env["date"], "commit": env["commit"],
           **flatten(results)}
    append_run_row(os.path.join(cfg["results_dir"], "all_runs.csv"), row)
    print(f"\nDone. Results in {out_dir}; row appended to all_runs.csv")


if __name__ == "__main__":
    main()
