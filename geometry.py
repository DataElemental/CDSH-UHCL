"""Measure the embedding geometry of a trained checkpoint against the UHCL margin ladder.

    python geometry.py --config configs/abl_D.json \
        --ckpt content/checkpoints/ablD_cifar100_r18_seed1_last.pth --out results_geometry/D_seed1

Anchor view : cosine between each CIFAR-100 test anchor and one partner per role (f+, f-, c-, CIFAR-10,
              SVHN, noise), compared with the row-0 ceilings 1 - sum(alpha) implied by the config's margins.
Tuple view  : canonical 6-position tuples [anchor, f+, f-, c-, ood, noise]; mean similarity matrix S and the
              per-level ceilings c_j = 1 - sum_{m<=j} alpha_m, valid for every pair (k, j), k<j (defined only where both roles were trained).
Also        : noise-direction statistics, and the UHCL loss of the config on held-out tuples.
Writes <out>.json (summary) and <out>.npz (raw per-pair cosines, for histograms).
"""
import argparse
import json
import os

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from torchvision import datasets

from uhcl.data import CIFAR100Hierarchy, RandomNoiseDataset, get_transforms
from uhcl.evaluate import load_checkpoint_for_evaluation
from uhcl.loss import FULL_ROLES, level_margins, uhcl

ALIAS = {"neg": ["f-", "c-"], "outlier": ["ood", "noise"]}
PARTNERS = ["f+", "f-", "c-", "ood_c10", "ood_svhn", "noise"]


@torch.no_grad()
def embed(ds, model, device, n=None, seed=0, bs=256):
    """Normalised embeddings of (a random subset of) a dataset."""
    if n is not None and n < len(ds):
        ds = Subset(ds, np.random.default_rng(seed).choice(len(ds), n, replace=False))
    zs, fine, coarse = [], [], []
    for b in DataLoader(ds, batch_size=bs, shuffle=False, num_workers=0):
        z, _ = model(b[0].to(device))
        zs.append(F.normalize(z.float(), dim=1).cpu())
        n_b = len(b[0])
        fine.append(torch.as_tensor(b[1]) if len(b) > 1 else torch.zeros(n_b, dtype=torch.long))
        coarse.append(torch.as_tensor(b[2]) if len(b) > 2 else torch.zeros(n_b, dtype=torch.long))
    return torch.cat(zs), torch.cat(fine).numpy(), torch.cat(coarse).numpy()


class TupleBuilder:
    """Draws held-out index tuples (anchor, f+, f-, c-, OOD from CIFAR-10/SVHN, noise) into one embedding bank."""
    """Draws tuples of indices into one bank = [inliers | cifar10 | svhn | noise]."""

    def __init__(self, fine, coarse, n_c10, n_svhn, n_noise, seed):
        self.fine, self.coarse = fine, coarse
        self.n_in = len(fine)
        self.rng = np.random.default_rng(seed)
        self.off = {"c10": self.n_in, "svhn": self.n_in + n_c10, "noise": self.n_in + n_c10 + n_svhn}
        self.n = {"c10": n_c10, "svhn": n_svhn, "noise": n_noise}
        self.byfine = {c: np.where(fine == c)[0] for c in np.unique(fine)}
        self.bycoarse = {c: np.where(coarse == c)[0] for c in np.unique(coarse)}

    def draw(self, role, a, ood_pool="both"):
        rng = self.rng
        if role == "anchor":
            return a
        if role == "f+":
            c = self.byfine[self.fine[a]]
            c = c[c != a]
            return rng.choice(c) if len(c) else a
        if role == "f-":
            c = self.bycoarse[self.coarse[a]]
            return rng.choice(c[self.fine[c] != self.fine[a]])
        if role in ("c-", "neg"):
            col = self.coarse if role == "c-" else self.fine
            while True:
                j = int(rng.integers(self.n_in))
                if col[j] != col[a]:
                    return j
        if role == "noise":
            return self.off["noise"] + int(rng.integers(self.n["noise"]))
        if role in ("ood_c10", "ood_svhn"):
            k = role[4:]
            return self.off[k] + int(rng.integers(self.n[k]))
        if role == "ood":
            k = {"cifar10": "c10", "svhn": "svhn"}.get(ood_pool, rng.choice(["c10", "svhn"]))
            return self.off[k] + int(rng.integers(self.n[k]))
        raise ValueError(role)

    def tuples(self, roles, anchors, ood_pool="both"):
        out = np.empty((len(anchors), len(roles)), dtype=np.int64)
        for t, a in enumerate(anchors):
            for p, r in enumerate(roles):
                if r == "outlier":
                    r = self.rng.choice(["ood", "noise"])
                out[t, p] = self.draw(r, int(a), ood_pool)
        return out


def config_positions(roles):
    """canonical role -> config position (neg/outlier alias to two canonical roles)."""
    pos = {}
    for p, r in enumerate(roles):
        for c in ALIAS.get(r, [r]):
            pos[c] = p
    return pos


def ceiling(i, j, margins):
    """c_ij = 1 - sum_{m=i+1..j} alpha_m for config positions i<j (the weaker, pair-specific bound)."""
    return 1.0 - sum(margins[m] for m in range(i + 1, j + 1))


def level_ceiling(j, margins):
    """c_j = 1 - sum_{m=1..j} alpha_m: bounds S_kj for EVERY k<j in a satisfied tuple (take i=0 in the margin inequality)."""
    return ceiling(0, j, margins)


def stats(x):
    """Mean, std and 5/95% quantiles of a cosine sample."""
    x = np.asarray(x, dtype=np.float64)
    q = np.quantile(x, [0.05, 0.5, 0.95])
    return {"mean": float(x.mean()), "std": float(x.std()), "q05": float(q[0]),
            "q50": float(q[1]), "q95": float(q[2])}


def main():
    """Measure anchor-view and tuple-view cosines of one checkpoint against the ceilings; writes <out>.json and <out>.npz."""
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
    p.add_argument("--n", type=int, default=10000, help="samples per set (anchors, CIFAR-10, SVHN, noise)")
    p.add_argument("--train-n", type=int, default=5000, help="train anchors for the no-augmentation loss gap (0=skip)")
    p.add_argument("--device", default=None)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    cfg = json.load(open(args.config))
    for kv in args.set:
        k, v = kv.split("=", 1)
        try:
            v = json.loads(v)
        except json.JSONDecodeError:
            pass
        cfg[k] = v
    cfg["device"] = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    device = cfg["device"]
    exp = load_checkpoint_for_evaluation(cfg, args.ckpt)
    model = exp["model"]
    roles = exp["roles"]
    margin_mode = cfg.get("margin_mode", "position")
    margin_budget = cfg.get("margin_budget", 1.0)
    margins = level_margins(roles, cfg["alpha"], cfg["alpha_decay"], margin_mode, margin_budget)
    tte = get_transforms("cifar100", "test")

    zin, fine, coarse = embed(exp["in_test"], model, device, args.n, args.seed)
    zc10, _, _ = embed(datasets.CIFAR10("./data", train=False, transform=tte, download=True), model, device, args.n, args.seed)
    zsv, _, _ = embed(datasets.SVHN("./data", split="test", transform=tte, download=True), model, device, args.n, args.seed)
    noise = RandomNoiseDataset(args.n, (3, 32, 32), kind=cfg.get("noise_type", "uniform"))
    zno, _, _ = embed(noise, model, device)
    bank = torch.cat([zin, zc10, zsv, zno])
    tb = TupleBuilder(fine, coarse, len(zc10), len(zsv), len(zno), args.seed)
    anchors = np.arange(len(zin))
    pos = config_positions(roles)
    res = {"config": os.path.basename(args.config), "ckpt": args.ckpt, "roles": roles,
           "margins": {str(k): v for k, v in margins.items()}, "n": len(zin), "margin_mode": margin_mode}
    raw = {}

    # ---- anchor view -------------------------------------------------------------------------
    res["anchor_view"] = {}
    for r in PARTNERS:
        idx = np.array([tb.draw(r, int(a)) for a in anchors])
        cos = (zin * bank[idx]).sum(1).numpy()
        raw[r] = cos
        canon = "ood" if r.startswith("ood") else r
        ceil = ceiling(0, pos[canon], margins) if canon in pos else None
        d = stats(cos)
        d["ceiling"] = ceil
        d["frac_above_ceiling"] = None if ceil is None else float((cos > ceil).mean())
        res["anchor_view"][r] = d

    # ---- noise direction ---------------------------------------------------------------------
    nstar = F.normalize(zno.mean(0), dim=0)
    res["noise_dir"] = {"mean_resultant_length": float(zno.mean(0).norm()),
                        "cos_to_nstar": {k: stats((z @ nstar).numpy()) for k, z in
                                         (("cifar100_test", zin), ("cifar10", zc10), ("svhn", zsv))}}
    for k, z in (("cifar100_test", zin), ("cifar10", zc10), ("svhn", zsv)):
        raw[f"nstar_{k}"] = (z @ nstar).numpy()

    # ---- tuple view (canonical roles) --------------------------------------------------------
    res["tuple_view"] = {}
    for pool, name in (("cifar10", "c10"), ("svhn", "svhn")):
        T = tb.tuples(FULL_ROLES, anchors, pool)
        S = torch.bmm(bank[T], bank[T].transpose(1, 2)).numpy()
        C = np.full((6, 6), np.nan)
        for i, ri in enumerate(FULL_ROLES):
            for j, rj in enumerate(FULL_ROLES):
                if i < j and ri in pos and rj in pos and pos[ri] < pos[rj]:
                    C[i, j] = level_ceiling(pos[rj], margins)
        res["tuple_view"][name] = {"mean": S.mean(0).tolist(), "std": S.std(0).tolist(),
                                   "ceiling": np.where(np.isnan(C), None, C).tolist()}
        raw[f"S_{name}"] = S[:2000]

    # ---- held-out loss of this config ---------------------------------------------------------
    pool = cfg["outlier_dataset"]

    def config_loss(z_in, f, c, n_anchor):
        tbl = TupleBuilder(f, c, len(zc10), len(zsv), len(zno), args.seed)
        tbl.off = {"c10": len(z_in), "svhn": len(z_in) + len(zc10), "noise": len(z_in) + len(zc10) + len(zsv)}
        bk = torch.cat([z_in, zc10, zsv, zno])
        a = np.arange(n_anchor) % len(z_in)
        T = tbl.tuples(roles, a, pool)
        e = bk[T].to(device)
        return float(uhcl(e, roles=roles, alpha_base=cfg["alpha"], alpha_decay=cfg["alpha_decay"],
                          margin_mode=margin_mode, margin_budget=margin_budget))

    res["loss_test_noaug"] = config_loss(zin, fine, coarse, len(zin))
    if args.train_n:
        trn = CIFAR100Hierarchy("./data", train=True, transform=tte, download=True)
        ztr, ftr, ctr = embed(trn, model, device, args.train_n, args.seed)
        res["loss_train_noaug"] = config_loss(ztr, ftr, ctr, len(ztr))

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    json.dump(res, open(args.out + ".json", "w"), indent=1)
    np.savez_compressed(args.out + ".npz", **raw)
    av = res["anchor_view"]
    print(f"{os.path.basename(args.out)}: roles={roles}")
    for r in PARTNERS:
        d = av[r]
        c = "  -  " if d["ceiling"] is None else f"{d['ceiling']:.3f}"
        print(f"  {r:9s} mean {d['mean']:+.3f}  q05 {d['q05']:+.3f}  q95 {d['q95']:+.3f}  ceiling {c}")
    print(f"  noise R={res['noise_dir']['mean_resultant_length']:.3f}  loss test/train(no aug) "
          f"{res['loss_test_noaug']:.4f}/{res.get('loss_train_noaug', float('nan')):.4f}")


if __name__ == "__main__":
    main()
