"""Pixel-replacement corruption trajectory on FROZEN backbones (no training).

Step n (of N) replaces a fraction n/N of the pixel positions of a real image by uniform noise U[0,1)
(the training noise, drawn in the network input space). One random permutation per image fixes the order,
so the corrupted sets are nested (the trajectory is monotone). A "pixel" is a spatial position: all
three channels are replaced. Start images: CIFAR-100 test (inlier), CIFAR-10 test, SVHN test (outliers).

    python pixel_trajectory.py --models A B C D E --seeds 1 2 3 --out results_pixel_traj

Per step and start set: mean cosine to the clean embedding, mean cosine to the model's noise direction
(mean of 500 noise embeddings), and the mean probabilities of the 3-class probe (refit exactly as in the
mixing trajectory of uhcl.evaluate, on the training features of the frozen backbone).
"""
import argparse
import json
import os

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Subset
from torchvision import datasets

from uhcl.data import RandomNoiseDataset, get_transforms
from uhcl.evaluate import (collect_eval_images, extract_eval_features, fit_three_class_probe,
                           load_checkpoint_for_evaluation)


@torch.no_grad()
def emb(model, x, bs=500):
    return torch.cat([F.normalize(model(x[i:i + bs])[0].float(), dim=1) for i in range(0, len(x), bs)])


def pixel_trajectory(model, probe, x0, noise_dir, steps, gen, bs=500):
    """x0: [n,3,H,W] on device. Returns dict of lists over steps 0..steps."""
    n, _, H, W = x0.shape
    P = H * W
    order = torch.argsort(torch.rand(n, P, device=x0.device, generator=gen), dim=1)  # per-image pixel order
    rank = torch.empty_like(order)
    rank.scatter_(1, order, torch.arange(P, device=x0.device).expand(n, P))           # rank of each position
    eps = torch.rand(x0.shape, device=x0.device, generator=gen)                      # fixed noise realisation
    clean = emb(model, x0)
    out = {k: [] for k in ("step", "frac", "cos_clean", "cos_noise", "p_in", "p_out", "p_noise")}
    for s in range(steps + 1):
        k = int(round(s / steps * P))
        mask = (rank < k).unsqueeze(1)                       # [n,1,H,W] positions already replaced
        xt = torch.where(mask.view(n, 1, H, W), eps, x0)
        z = emb(model, xt)
        pr = F.softmax(probe(z), dim=1).cpu()
        out["step"].append(s); out["frac"].append(k / P)
        out["cos_clean"].append(float((z * clean).sum(1).mean()))
        out["cos_noise"].append(float((z @ noise_dir).mean()))
        out["p_in"].append(float(pr[:, 0].mean())); out["p_out"].append(float(pr[:, 1].mean()))
        out["p_noise"].append(float(pr[:, 2].mean()))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=list("ABCDE"))
    ap.add_argument("--seeds", nargs="+", type=int, default=[1, 2, 3])
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--out", default="results_pixel_traj")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tte = get_transforms("cifar100", "test")
    for m in args.models:
        for seed in args.seeds:
            path = f"{args.out}/{m}_seed{seed}.json"
            if os.path.exists(path):
                continue
            cfg = json.load(open(f"configs/abl_{m}.json"))
            cfg["device"] = dev
            ck = f"content/checkpoints/abl{m}_cifar100_r18_seed{seed}_last.pth"
            exp = load_checkpoint_for_evaluation(cfg, ck)
            model = exp["model"].eval()
            bs = cfg.get("eval_batch_size", 256)
            zs = [extract_eval_features(exp[k], model, dev, batch_size=bs, hierarchical=(k == "in_train"))[0]
                  for k in ("in_train", "out_train", "noise_train")]
            torch.manual_seed(seed)
            probe = fit_three_class_probe(in_features=zs[0], out_features=zs[1], noise_features=zs[2], device=dev,
                                          epochs=cfg.get("three_class_probe_epochs", 10), batch_size=bs,
                                          lr=cfg.get("three_class_probe_lr", 1e-3)).eval()
            nz = RandomNoiseDataset(500, (3, 32, 32), kind="uniform")
            noise_dir = F.normalize(emb(model, torch.stack([nz[i][0] for i in range(500)]).to(dev)).mean(0), dim=0)
            sets = {"c100": exp["in_test"],
                    "c10": datasets.CIFAR10("./data", train=False, transform=tte, download=True),
                    "svhn": datasets.SVHN("./data", split="test", transform=tte, download=True)}
            res = {}
            for name, ds in sets.items():
                idx = np.random.default_rng(0).choice(len(ds), min(args.n, len(ds)), replace=False)
                x0 = torch.stack([ds[int(i)][0] for i in idx]).to(dev)
                gen = torch.Generator(device=dev); gen.manual_seed(1000 + seed)
                res[name] = pixel_trajectory(model, probe, x0, noise_dir, args.steps, gen)
            json.dump(res, open(path, "w"))
            print("done", m, seed, flush=True)
            del exp, model, probe
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
