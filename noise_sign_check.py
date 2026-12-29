"""Sign of the similarity between EVERY real test image and noise images (not just the training anchor): fraction of (image, noise) pairs with positive cosine. Frozen A-E checkpoints, no training.
    PYTHONPATH=. python noise_sign_check.py D   (first 10 000 test images of CIFAR-100 / CIFAR-10 / SVHN against 300 uniform-noise images)"""
import json, sys, numpy as np, torch, torch.nn.functional as F
from torchvision import datasets
from uhcl.data import RandomNoiseDataset, get_transforms
from uhcl.evaluate import load_checkpoint_for_evaluation
dev = "cuda" if torch.cuda.is_available() else "cpu"
tte = get_transforms("cifar100", "test")
@torch.no_grad()
def emb(model, ds, n=None, bs=500):
    idx = range(len(ds)) if n is None else range(min(n, len(ds)))
    out = []
    for i in range(0, len(idx), bs):
        x = torch.stack([ds[j][0] for j in idx[i:i + bs]]).to(dev)
        out.append(F.normalize(model(x)[0].float(), dim=1).cpu())
    return torch.cat(out)
rows = []
for m in sys.argv[1:]:
    for seed in (1, 2, 3):
        cfg = json.load(open(f"configs/abl_{m}.json")); cfg["device"] = dev
        exp = load_checkpoint_for_evaluation(cfg, f"content/checkpoints/abl{m}_cifar100_r18_seed{seed}_last.pth")
        model = exp["model"].eval()
        nz = RandomNoiseDataset(300, (3, 32, 32), kind="uniform")
        zn = emb(model, nz)
        res = {}
        for name, ds in (("CIFAR-100", exp["in_test"]), ("CIFAR-10", datasets.CIFAR10("./data", train=False, transform=tte)),
                         ("SVHN", datasets.SVHN("./data", split="test", transform=tte))):
            z = emb(model, ds, 10000)
            S = z @ zn.T                                   # every real image vs every noise sample
            res[name] = dict(frac_pairs_pos=float((S > 0).float().mean()), frac_img_pos=float((S.mean(1) > 0).float().mean()),
                             mean=float(S.mean()), p99=float(S.flatten().quantile(0.99)), max=float(S.max()))
        print(m, seed, json.dumps({k: {a: round(b, 4) for a, b in v.items()} for k, v in res.items()}), flush=True)
        del exp, model
