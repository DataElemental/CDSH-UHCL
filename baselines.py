"""Controlled baselines on the UHCL backbone (same R18, projector, data, augmentation, epochs, optimizer).

    python baselines.py --config configs/bl_ce.json --seed 1
    methods: ce      cross-entropy on the 100 fine classes (no outliers), MSP / energy scores
             oe      CE + Outlier Exposure (uniform-target loss on CIFAR-10/SVHN/noise outliers), MSP / energy
             supcon  flat supervised contrastive loss (two views per inlier), outliers only as negatives

Logits come from model.fine_head applied to the unnormalised projector output. Every model is also run
through evaluate_manuscript (kNN, probes, 3-class probe, label-free scores on the normalised embedding), so
the comparison with UHCL uses the same protocol; MSP/energy ("native") scores are added for ce/oe.
Outputs: <results_dir>/<experiment>/seed<k>/ and one row in <results_dir>/all_runs.csv.
"""
import argparse
import datetime
import json
import os
import random

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets
from tqdm import tqdm

from run import append_run_row, flatten, git_info, parse_value
from uhcl.common import set_seed
from uhcl.data import get_transforms
from uhcl.evaluate import evaluate_manuscript, load_checkpoint_for_evaluation
from uhcl.experiment import build_experiment, load_checkpoint, save_checkpoint
from uhcl.report import save_manuscript_results
from uhcl.sampler import diffuse_pixels, worker_init


class TwoView(Dataset):
    """Two independently augmented views of each inlier."""

    def __init__(self, ds):
        self.ds = ds

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, i):
        x1, f, _ = self.ds[i]
        x2, _, _ = self.ds[i]
        return x1, x2, f


class CorruptInlier(Dataset):
    """Inlier with probability p_real gets a fraction U(real_range) of its pixels replaced by noise (label kept)."""

    def __init__(self, ds, corrupt):
        self.ds, self.c = ds, corrupt

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, i):
        x, f, c = self.ds[i]
        if random.random() < self.c.get("p_real", 0.0):
            x = diffuse_pixels(x, random.uniform(*self.c.get("real_range", (0.05, 0.3))))
        return x, f, c


class OutlierMix(Dataset):
    """Outlier images: OOD with prob 1-noise_frac, uniform noise otherwise (index is ignored).
    corrupt (same dict as the UHCL sampler, used only by the bl_oec control): with probability p_real an OOD image has
    a fraction ~U(real_range) of its pixel positions replaced by noise; with probability p_noise the noise outlier is
    replaced by a real image (inlier or OOD, 50/50) with a fraction ~U(noise_range) (default 0.7-0.95) replaced."""

    def __init__(self, ood, noise, n, noise_frac, inl=None, corrupt=None):
        self.ood, self.noise, self.n, self.noise_frac = ood, noise, n, noise_frac
        self.inl, self.corrupt = inl, corrupt

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        c = self.corrupt
        if random.random() < self.noise_frac:
            if c and random.random() < c.get("p_noise", 0.0):
                src = self.inl if random.random() < 0.5 else self.ood
                x = src[random.randrange(len(src))][0]
                return diffuse_pixels(x, random.uniform(*c.get("noise_range", (0.7, 0.95))))
            return self.noise[random.randrange(len(self.noise))][0]
        x = self.ood[random.randrange(len(self.ood))][0]
        if c and random.random() < c.get("p_real", 0.0):
            x = diffuse_pixels(x, random.uniform(*c.get("real_range", (0.05, 0.3))))
        return x


def supcon_loss(z, labels, temp):
    """z [M,D] L2-normalised; labels [M] (-1 = outlier: never an anchor, no positives, still a negative)."""
    M = z.size(0)
    sim = (z @ z.T) / temp
    eye = torch.eye(M, dtype=torch.bool, device=z.device)
    sim = sim.masked_fill(eye, float("-inf"))
    log_prob = sim - torch.logsumexp(sim, dim=1, keepdim=True)
    pos = (labels[:, None] == labels[None, :]) & (labels[:, None] >= 0) & ~eye
    mean_pos = log_prob.masked_fill(~pos, 0).sum(1) / pos.sum(1).clamp(min=1)
    return -mean_pos[labels >= 0].mean()


def train_baseline(cfg, exp):
    """Train one baseline on the inlier training set (batches of cfg batch_size, shuffled) and return
    (checkpoint path, per-epoch history).

    ce:     CE of fine_head(z) on the inlier batch.
    oe:     CE + lam_oe * mean over the outlier batch of (logsumexp(logits) - mean(logits)), i.e. CE to the uniform
            distribution up to a constant; the outlier batch (outlier_batch images, default batch_size) is drawn by
            OutlierMix: OOD with probability 1 - noise_frac, uniform noise otherwise.
    supcon: supervised contrastive loss (temperature temp) on two augmented views of each inlier plus the outlier
            batch, whose images act only as negatives.
    Optimiser and schedule are those of UHCL: Adam, cosine decay from lr to min_lr over cfg epochs."""
    method, device, model = cfg["method"], cfg["device"], exp["model"]
    nw = cfg.get("sampler_workers", 6)
    bs = cfg["batch_size"]
    kw = dict(num_workers=nw, worker_init_fn=worker_init, persistent_workers=nw > 0,
              prefetch_factor=4 if nw > 0 else None, pin_memory=True, drop_last=True)
    in_train = exp["in_train"]
    corrupt = cfg.get("corrupt")
    if corrupt:
        in_train = CorruptInlier(in_train, corrupt)
    in_loader = DataLoader(TwoView(in_train) if method == "supcon" else in_train,
                           batch_size=bs, shuffle=True, **kw)
    out_loader = None
    if method in ("oe", "supcon"):
        out_loader = DataLoader(OutlierMix(exp["out_train"], exp["noise_train"], len(in_train),
                                           cfg.get("noise_frac", 0.5), exp["in_train"], corrupt),
                                batch_size=cfg.get("outlier_batch", bs), shuffle=False, **kw)
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg["epochs"], eta_min=cfg["min_lr"])
    history = []
    for ep in range(cfg["epochs"]):
        model.train()
        total, nb = 0.0, 0
        batches = zip(in_loader, out_loader) if out_loader is not None else ((b, None) for b in in_loader)
        for batch, xo in tqdm(batches, total=len(in_loader), desc=f"{method} {ep + 1}/{cfg['epochs']}"):
            if method == "supcon":
                x1, x2, f = batch
                X = torch.cat([x1, x2, xo]).to(device, non_blocking=True)
                emb, _ = model(X)
                f = f.to(device)
                labels = torch.cat([f, f, torch.full((len(xo),), -1, device=device)])
                loss = supcon_loss(emb, labels, cfg.get("temp", 0.1))
            else:
                x, f, _ = batch
                f = f.to(device)
                X = x if xo is None else torch.cat([x, xo])
                _, z = model(X.to(device, non_blocking=True))
                logits = model.fine_head(z)
                loss = F.cross_entropy(logits[:len(x)], f)
                if method == "oe":
                    lo = logits[len(x):]
                    loss = loss + cfg.get("lam_oe", 0.5) * (torch.logsumexp(lo, 1) - lo.mean(1)).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            total += float(loss)
            nb += 1
        sched.step()
        history.append({"epoch": ep + 1, "loss": total / max(nb, 1), "lr": sched.get_last_lr()[0]})
        print(f"epoch {ep + 1}: loss {history[-1]['loss']:.4f}")
    path = os.path.join(cfg["ckpt_dir"], f"{cfg['experiment_name']}_last.pth")
    save_checkpoint(model, path, cfg, exp["depth"])
    return path, history


@torch.no_grad()
def _logits(ds, model, device, bs=256):
    """Fine-head logits on the raw projector output z for every image of `ds`, and its labels (zeros if unlabelled)."""
    out, ys = [], []
    for b in DataLoader(ds, batch_size=bs, shuffle=False, num_workers=0):
        _, z = model(b[0].to(device))
        out.append(model.fine_head(z).float().cpu())
        ys.append(torch.as_tensor(b[1]) if len(b) > 1 else torch.zeros(len(b[0]), dtype=torch.long))
    return torch.cat(out), torch.cat(ys)


def native_scores(cfg, exp):
    """ID accuracy of the classifier and MSP / energy OOD scores (OOD = positive class)."""
    model, device = exp["model"].eval(), cfg["device"]
    tte = get_transforms("cifar100", "test")
    sets = {"CIFAR10": datasets.CIFAR10("./data", train=False, transform=tte),
            "SVHN": datasets.SVHN("./data", split="test", transform=tte), "noise": exp["noise_test"]}
    lid, yid = _logits(exp["in_test"], model, device)
    res = {"native_fine_acc": float((lid.argmax(1) == yid).float().mean())}
    scores = lambda l: {"msp": -F.softmax(l, 1).max(1).values.numpy(), "energy": -torch.logsumexp(l, 1).numpy()}
    sid = scores(lid)
    for name, ds in sets.items():
        so = scores(_logits(ds, model, device)[0])
        for s in ("msp", "energy"):
            y = np.r_[np.zeros(len(sid[s])), np.ones(len(so[s]))]
            res[f"{name}_{s}_AUROC"] = float(roc_auc_score(y, np.r_[sid[s], so[s]]))
            t = np.quantile(so[s], 0.05)  # 95% of OOD scored at least t
            res[f"{name}_{s}_FPR95"] = float((sid[s] >= t).mean())
    return res


def main():
    """CLI: train (unless --eval-only) and evaluate one baseline configuration for one seed. Results go to
    <results_dir>/<experiment>/seed<k>/ (manuscript_results.json, native_scores.json, config.json) and one row is
    appended to <results_dir>/all_runs.csv."""
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--set", nargs="*", action="extend", default=[], metavar="KEY=VALUE")
    p.add_argument("--eval-only", action="store_true")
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
    env = {"date": datetime.datetime.now().isoformat(timespec="seconds"), "torch": torch.__version__,
           **git_info()}
    json.dump(cfg, open(os.path.join(out_dir, "config.json"), "w"), indent=2)

    history = []
    if args.eval_only:
        ckpt = cfg["resume_ckpt_path"]
    else:
        exp = build_experiment(cfg)
        if cfg.get("resume_ckpt_path"):  # warm start (adaptation runs)
            load_checkpoint(exp["model"], cfg["resume_ckpt_path"], cfg["device"], exp["depth"])
            print(f"Warm start from {cfg['resume_ckpt_path']}")
        ckpt, history = train_baseline(cfg, exp)
    exp = load_checkpoint_for_evaluation(cfg, ckpt)
    native = native_scores(cfg, exp) if cfg["method"] in ("ce", "oe") else {}
    results = evaluate_manuscript(cfg, exp)
    save_manuscript_results(results, out_dir)
    json.dump(native, open(os.path.join(out_dir, "native_scores.json"), "w"), indent=2)

    row = {"experiment": base_name, "seed": cfg["seed"], "depth": cfg["depth"], "method": cfg["method"],
           "outlier_dataset": cfg["outlier_dataset"], "epochs": cfg["epochs"],
           "probe_ood": cfg.get("probe_ood", cfg["outlier_dataset"]),
           "final_train_loss": history[-1]["loss"] if history else None,
           "checkpoint": ckpt, "date": env["date"], "commit": env["commit"], **flatten(results), **native}
    append_run_row(os.path.join(cfg["results_dir"], "all_runs.csv"), row)
    print(f"\nDone. Results in {out_dir}")


if __name__ == "__main__":
    main()
