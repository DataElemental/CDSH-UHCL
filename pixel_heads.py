"""Classification-head predictions along the pixel-replacement trajectory (frozen backbones, no training).

Models with trained heads: D+CE (auxD_w0.1: fine + coarse head), CE and OE baselines (fine head; coarse
prediction = coarse class of the predicted fine class). Test subset: 10 CIFAR-100 test images per fine class
(1000 images, every fine and coarse label present). Step s replaces round(s/N * 1024) pixel positions
(nested, per-image random order) by U[0,1) noise in the network input space; heads act on the raw projector output.

    python pixel_heads.py --out results_pixel_heads
Writes <model>_seed<k>.json (curves) and examples.json (per-step predictions for a few images, seed 1).
"""
import argparse
import json
import os

import numpy as np
import torch
import torch.nn.functional as F
from torchvision import datasets

from uhcl.data import CIFAR100Hierarchy, get_transforms
from uhcl.evaluate import load_checkpoint_for_evaluation

MODELS = {  # key: (config, checkpoint stem, has coarse head)
    "D+CE": ("configs/abl_D.json", "auxD_w0.1_cifar100_r18", True),
    "CE": ("configs/bl_ce.json", "blCE_cifar100_r18", False),
    "OE": ("configs/bl_oe.json", "blOE_cifar100_r18", False),
    "Dc+CE": ("configs/abl_Dc.json", "auxDc_w0.1_cifar100_r18", True),
    "OEc": ("configs/bl_oec.json", "blOEc_cifar100_r18", False),
}
FRACS = [0, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9, 1.0]


@torch.no_grad()
def predict(model, x, f2c, coarse_head, bs=500):
    pf, pc = [], []
    for i in range(0, len(x), bs):
        _, z = model(x[i:i + bs])
        pf.append(F.softmax(model.fine_head(z).float(), 1))
        pc.append(F.softmax(model.coarse_head(z).float(), 1) if coarse_head else None)
    pf = torch.cat(pf)
    if coarse_head:
        pc = torch.cat(pc)
    else:  # coarse probability = sum of fine probabilities inside each superclass
        pc = torch.zeros(len(pf), 20, device=pf.device).index_add_(1, f2c, pf)
    return pf, pc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-class", type=int, default=10)
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--seeds", nargs="+", type=int, default=[1, 2, 3])
    ap.add_argument("--out", default="results_pixel_heads")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    ds = CIFAR100Hierarchy("./data", train=False, transform=get_transforms("cifar100", "test"), download=True)
    f2c = torch.tensor([ds.fine_to_coarse[i] for i in range(100)], device=dev)
    labels = np.array([ds[i][1] for i in range(len(ds))])
    rng = np.random.default_rng(0)
    idx = np.concatenate([rng.choice(np.where(labels == c)[0], args.per_class, replace=False) for c in range(100)])
    x0 = torch.stack([ds[int(i)][0] for i in idx]).to(dev)
    yf = torch.tensor(labels[idx], device=dev)
    yc = f2c[yf]
    n, P = len(idx), 32 * 32
    names = datasets.CIFAR100("./data", train=False).classes

    ex = {}
    for key, (cfgf, stem, has_c) in MODELS.items():
        for seed in args.seeds:
            path = f"{args.out}/{key.replace('+', '')}_seed{seed}.json"
            if os.path.exists(path) or not os.path.exists(f"content/checkpoints/{stem}_seed{seed}_last.pth"):
                continue
            cfg = json.load(open(cfgf)); cfg["device"] = dev
            exp = load_checkpoint_for_evaluation(cfg, f"content/checkpoints/{stem}_seed{seed}_last.pth")
            model = exp["model"].eval()
            gen = torch.Generator(device=dev); gen.manual_seed(1000 + seed)   # same noise for every model
            order = torch.argsort(torch.rand(n, P, device=dev, generator=gen), dim=1)
            rank = torch.empty_like(order); rank.scatter_(1, order, torch.arange(P, device=dev).expand(n, P))
            eps = torch.rand(x0.shape, device=dev, generator=gen)
            cur = {k: [] for k in ("frac", "fine_acc", "coarse_acc", "fine_conf", "coarse_conf", "top_class_share")}
            for s in range(args.steps + 1):
                k = int(round(s / args.steps * P))
                xt = torch.where((rank < k).view(n, 1, 32, 32), eps, x0)
                pf, pc = predict(model, xt, f2c, has_c)
                top = pf.argmax(1)
                cur["frac"].append(k / P)
                cur["fine_acc"].append(float((top == yf).float().mean()))
                cur["coarse_acc"].append(float((pc.argmax(1) == yc).float().mean()))
                cur["fine_conf"].append(float(pf.max(1).values.mean()))
                cur["coarse_conf"].append(float(pc.max(1).values.mean()))
                cur["top_class_share"].append(float(torch.bincount(top, minlength=100).max() / n))
                if seed == 1 and s in [round(f * args.steps) for f in FRACS]:
                    ex.setdefault(key, {})[s / args.steps] = {
                        "fine": top.cpu().tolist(), "fine_p": pf.max(1).values.cpu().tolist(),
                        "coarse": pc.argmax(1).cpu().tolist(), "coarse_p": pc.max(1).values.cpu().tolist()}
            json.dump(cur, open(path, "w"))
            print("done", key, seed, flush=True)
            del exp, model
            torch.cuda.empty_cache()
    if ex:
        # example images: store the clean image and the noisy versions (seed 1 noise) for the filmstrip
        gen = torch.Generator(device=dev); gen.manual_seed(1001)
        order = torch.argsort(torch.rand(n, P, device=dev, generator=gen), dim=1)
        rank = torch.empty_like(order); rank.scatter_(1, order, torch.arange(P, device=dev).expand(n, P))
        eps = torch.rand(x0.shape, device=dev, generator=gen)
        frames = {}
        for f in FRACS:
            k = int(round(round(f * args.steps) / args.steps * P))
            frames[f] = torch.where((rank < k).view(n, 1, 32, 32), eps, x0).half().cpu().numpy()
        np.savez_compressed(f"{args.out}/frames.npz", **{f"f{f}": v for f, v in frames.items()},
                            idx=idx, yf=yf.cpu().numpy())
        json.dump({"examples": ex, "fine_names": names}, open(f"{args.out}/examples.json", "w"))


if __name__ == "__main__":
    main()
