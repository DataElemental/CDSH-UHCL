"""Classifier-free class identity along the pixel-replacement trajectory (frozen backbones, no training).

Nearest-class-mean (prototype) accuracy on the L2-normalised embedding: class means are computed from the clean
CIFAR-100 TRAIN embeddings of the same model; fine = nearest of 100 means, coarse = nearest of 20 means.
Same 1000 test images (10 per fine class), same pixel order and noise realisation as pixel_heads.py.

    python pixel_proto.py --out results_pixel_proto
"""
import argparse
import json
import os

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from uhcl.data import CIFAR100Hierarchy, get_transforms
from uhcl.evaluate import load_checkpoint_for_evaluation

# key: (config, checkpoint stem, seeds)
MODELS = {
    **{k: (f"configs/abl_{k}.json", f"abl{k}_cifar100_r18", (1, 2, 3)) for k in "ABCDE"},
    "Dc": ("configs/abl_Dc.json", "ablDc_cifar100_r18", (1, 2, 3)),
    "D+CE": ("configs/abl_D.json", "auxD_w0.1_cifar100_r18", (1, 2, 3)),
    "CE": ("configs/bl_ce.json", "blCE_cifar100_r18", (1, 2, 3)),
    "OE": ("configs/bl_oe.json", "blOE_cifar100_r18", (1, 2, 3)),
    "SupCon": ("configs/bl_supcon.json", "blSupCon_cifar100_r18", (1, 2, 3)),
    "Dc+CE": ("configs/abl_Dc.json", "auxDc_w0.1_cifar100_r18", (1, 2, 3)),   # D_c with aux CE 0.1
    "OEc": ("configs/bl_oec.json", "blOEc_cifar100_r18", (1, 2, 3)),          # OE + matched noisy augmentation
}


@torch.no_grad()
def emb(model, x, bs=500):
    return torch.cat([F.normalize(model(x[i:i + bs])[0].float(), dim=1) for i in range(0, len(x), bs)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-class", type=int, default=10)
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--models", nargs="+", default=list(MODELS))
    ap.add_argument("--out", default="results_pixel_proto")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tte = get_transforms("cifar100", "test")
    te = CIFAR100Hierarchy("./data", train=False, transform=tte, download=True)
    tr = CIFAR100Hierarchy("./data", train=True, transform=tte, download=True)
    f2c = torch.tensor([te.fine_to_coarse[i] for i in range(100)], device=dev)
    labels = np.array([te[i][1] for i in range(len(te))])
    rng = np.random.default_rng(0)
    idx = np.concatenate([rng.choice(np.where(labels == c)[0], args.per_class, replace=False) for c in range(100)])
    x0 = torch.stack([te[int(i)][0] for i in idx]).to(dev)
    yf = torch.tensor(labels[idx], device=dev); yc = f2c[yf]
    n, P = len(idx), 32 * 32
    xtr = torch.stack([tr[i][0] for i in range(len(tr))])            # CPU, 50000x3x32x32
    ytr = torch.tensor([tr[i][1] for i in range(len(tr))], device=dev)
    ytr_c = f2c[ytr]

    for key in args.models:
        cfgf, stem, seeds = MODELS[key]
        for seed in seeds:
            ck = f"content/checkpoints/{stem}_seed{seed}_last.pth"
            path = f"{args.out}/{key.replace('+', '')}_seed{seed}.json"
            if os.path.exists(path) or not os.path.exists(ck):
                continue
            cfg = json.load(open(cfgf)); cfg["device"] = dev
            model = load_checkpoint_for_evaluation(cfg, ck)["model"].eval()
            ztr = torch.cat([emb(model, xtr[i:i + 2000].to(dev)) for i in range(0, len(xtr), 2000)])
            Mf = F.normalize(torch.stack([ztr[ytr == c].mean(0) for c in range(100)]), dim=1)
            Mc = F.normalize(torch.stack([ztr[ytr_c == c].mean(0) for c in range(20)]), dim=1)
            gen = torch.Generator(device=dev); gen.manual_seed(1000 + seed)
            order = torch.argsort(torch.rand(n, P, device=dev, generator=gen), dim=1)
            rank = torch.empty_like(order); rank.scatter_(1, order, torch.arange(P, device=dev).expand(n, P))
            eps = torch.rand(x0.shape, device=dev, generator=gen)
            cur = {"frac": [], "fine_acc": [], "coarse_acc": [], "fine_cos": []}
            for s in range(args.steps + 1):
                k = int(round(s / args.steps * P))
                z = emb(model, torch.where((rank < k).view(n, 1, 32, 32), eps, x0))
                sf = z @ Mf.T
                cur["frac"].append(k / P)
                cur["fine_acc"].append(float((sf.argmax(1) == yf).float().mean()))
                cur["coarse_acc"].append(float(((z @ Mc.T).argmax(1) == yc).float().mean()))
                cur["fine_cos"].append(float(sf.max(1).values.mean()))   # max cosine to a class mean (the prototype score)
            json.dump(cur, open(path, "w"))
            print("done", key, seed, flush=True)
            del model, ztr
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
