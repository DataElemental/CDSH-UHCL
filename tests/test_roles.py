"""Each role config: sampler shapes, finite loss, margins. Run: python -m tests.test_roles"""
import torch
from uhcl.loss import uhcl, level_margins, check_roles
from uhcl.sampler import sample_hierarchy_batch

CONFIGS = {
    "A": ["anchor", "f+", "neg"],
    "B": ["anchor", "f+", "f-", "c-"],
    "C": ["anchor", "f+", "f-", "c-", "ood"],
    "D": ["anchor", "f+", "f-", "c-", "ood", "noise"],
    "E": ["anchor", "f+", "f-", "c-", "outlier"],
}


class FakeHier:
    def __init__(self, n_fine=20, per=10, n_coarse=4):
        self.targets, self.coarse = [], []
        self.fine_label_indices, self.coarse_label_indices = {}, {}
        for f in range(n_fine):
            for _ in range(per):
                i = len(self.targets)
                self.targets.append(f); self.coarse.append(f % n_coarse)
                self.fine_label_indices.setdefault(f, []).append(i)
                self.coarse_label_indices.setdefault(f % n_coarse, []).append(i)
    def __len__(self): return len(self.targets)
    def __getitem__(self, i): return torch.randn(3, 8, 8), self.targets[i], self.coarse[i]


class FakeUnl:
    def __len__(self): return 50
    def __getitem__(self, i): return torch.randn(3, 8, 8), -1


for name, roles in CONFIGS.items():
    check_roles(roles)
    ds = FakeHier()
    X, yf, yc = sample_hierarchy_batch(ds, FakeUnl(), FakeUnl(), 16, "cpu", roles=roles, is_hierarchical=True)
    n_in = sum(r in ("anchor", "f+", "f-", "c-", "neg") for r in roles)
    assert X.shape == (16, len(roles), 3, 8, 8), X.shape
    assert yf.shape == (16, n_in) and yc.shape == (16, n_in)
    assert (yf[:, 0] == yf[:, 1]).all()                      # f+ shares the anchor's fine class
    if "f-" in roles: assert ((yf[:, 2] != yf[:, 0]) & (yc[:, 2] == yc[:, 0])).all()
    if "c-" in roles: assert (yc[:, roles.index("c-")] != yc[:, 0]).all()
    emb = torch.nn.functional.normalize(torch.randn(16, len(roles), 32, requires_grad=True), dim=-1)
    loss = uhcl(emb, roles=roles)
    assert torch.isfinite(loss), name
    m = level_margins(roles)
    assert all(m[j] > m[j - 1] for j in range(2, len(roles))) and sum(m.values()) <= 1 + 1e-9
    print(name, roles, "loss=%.3f" % loss.item(), "margins", {j: round(a, 4) for j, a in m.items()}, "sum=%.3f" % sum(m.values()))

# noise penalty only with a noise role: identical embeddings -> D has extra term, C does not
e = torch.nn.functional.normalize(torch.ones(2, 6, 4), dim=-1)
assert uhcl(e, roles=CONFIGS["D"]) > uhcl(e[:, :5], roles=CONFIGS["C"])
print("all role tests passed")

from uhcl.sampler import TupleDataset
from torch.utils.data import DataLoader
for name, roles in CONFIGS.items():
    X, yf, yc = next(iter(DataLoader(TupleDataset(FakeHier(), FakeUnl(), FakeUnl(), roles, True), batch_size=8)))
    assert X.shape[:2] == (8, len(roles)) and (yf[:, 0] == yf[:, 1]).all(), name
print("TupleDataset ok")
