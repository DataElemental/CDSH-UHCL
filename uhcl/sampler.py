"""Tuple sampling: builds UHCL training tuples [anchor, f+, f-, c-, ood, noise] (or any subset of roles) from the inlier,
OOD and noise datasets; TupleDataset lets DataLoader workers build tuples in parallel."""
import copy
import json
import os
import random
from collections import defaultdict
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.manifold import TSNE
from sklearn.metrics import roc_auc_score
from sklearn.neighbors import KNeighborsClassifier
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import datasets, models, transforms
from tqdm import tqdm

from .loss import FULL_ROLES, INLIER_ROLES, check_roles


def _unpack(item):
    """(x, fine, coarse) for hierarchical sets, (x, label) for flat ones -> (x, fine, coarse)."""
    if len(item) == 3:
        return item
    return item[0], item[1], 0


def _draw_inlier(ds, role, idx0, fine0, coarse0, hier):
    """Return index of the sample for an inlier role relative to the anchor."""
    label_idx = ds.fine_label_indices if hier else ds.label_indices
    if role == "f+":
        cands = [i for i in label_idx[fine0] if i != idx0]
        return random.choice(cands) if cands else idx0
    if role == "f-":
        if hier:
            cands = [i for i in ds.coarse_label_indices[coarse0] if ds.targets[i] != fine0]
            return random.choice(cands)
        labels = [l for l in label_idx if l != fine0]
        return random.choice(label_idx[random.choice(labels)])
    if role == "c-":
        coarses = [c for c in ds.coarse_label_indices if c != coarse0]
        return random.choice(ds.coarse_label_indices[random.choice(coarses)])
    if role == "neg":  # flat negative: any other fine class
        labels = [l for l in label_idx if l != fine0]
        return random.choice(label_idx[random.choice(labels)])
    raise ValueError(role)


def sample_hierarchy_batch(in_dataset, out_dataset, noise_dataset,
                           batch_size, device, roles=None, is_hierarchical=False,
                           anchors_per_fine=1):
    """
    Build [B, len(roles), C, H, W] tuples. Position p is drawn according to roles[p].
    Roles: anchor, f+ (same fine), f- (same coarse, other fine; other class if flat data),
    c- (other coarse), neg (any other fine class), ood, noise, outlier (random ood/noise).
    Returns (X, y_fine, y_coarse) with labels for the inlier positions only, in role order
    (y_coarse is zeros for flat datasets).
    """
    roles = check_roles(roles if roles is not None else FULL_ROLES)
    if "c-" in roles and not is_hierarchical:
        raise ValueError("role 'c-' needs a hierarchical (coarse-labelled) inlier set")
    if "f-" in roles and "neg" in roles:
        raise ValueError("use either 'f-' or 'neg', not both")
    inlier_roles = [r for r in roles if r in INLIER_ROLES]

    label_idx = in_dataset.fine_label_indices if is_hierarchical else in_dataset.label_indices
    labels = list(label_idx.keys())
    random.shuffle(labels)

    per_label = max(anchors_per_fine, -(-batch_size // len(labels)))  # fill the batch
    X_batch, yfine_batch, ycoarse_batch = [], [], []
    for label in labels:
        for _ in range(per_label):
            idx0 = int(np.random.choice(label_idx[label]))
            x0, fine0, coarse0 = _unpack(in_dataset[idx0])
            xs, yf, yc = [], [], []
            for role in roles:
                if role == "anchor":
                    x, f, c = x0, fine0, coarse0
                elif role in INLIER_ROLES:
                    x, f, c = _unpack(in_dataset[_draw_inlier(in_dataset, role, idx0, fine0, coarse0, is_hierarchical)])
                else:
                    kind = role
                    if role == "outlier":
                        kind = random.choice(["ood", "noise"])
                    ds = out_dataset if kind == "ood" else noise_dataset
                    x = ds[np.random.randint(len(ds))][0]
                    xs.append(x)
                    continue
                xs.append(x); yf.append(f); yc.append(c)
            X_batch.append(torch.stack(xs)); yfine_batch.append(yf); ycoarse_batch.append(yc)

    order = np.random.permutation(len(X_batch))[:batch_size]
    X = torch.stack([X_batch[i] for i in order]).to(device)
    yf = torch.tensor([yfine_batch[i] for i in order], dtype=torch.long, device=device)
    yc = torch.tensor([ycoarse_batch[i] for i in order], dtype=torch.long, device=device)
    return X, yf, yc


def sample_tuple(in_dataset, out_dataset, noise_dataset, roles, is_hierarchical, label):
    """One tuple for an anchor of class `label`. Returns (X [N,C,H,W], yfine list, ycoarse list)."""
    label_idx = in_dataset.fine_label_indices if is_hierarchical else in_dataset.label_indices
    idx0 = random.choice(label_idx[label])
    x0, fine0, coarse0 = _unpack(in_dataset[idx0])
    xs, yf, yc = [], [], []
    for role in roles:
        if role == "anchor":
            x, f, c = x0, fine0, coarse0
        elif role in INLIER_ROLES:
            x, f, c = _unpack(in_dataset[_draw_inlier(in_dataset, role, idx0, fine0, coarse0, is_hierarchical)])
        else:
            kind = random.choice(["ood", "noise"]) if role == "outlier" else role
            ds = out_dataset if kind == "ood" else noise_dataset
            xs.append(ds[random.randrange(len(ds))][0])
            continue
        xs.append(x); yf.append(f); yc.append(c)
    return torch.stack(xs), yf, yc


class TupleDataset(Dataset):
    """Each item is one UHCL tuple; anchor classes cycle so every batch is class-balanced.
    Use with a DataLoader (num_workers>0) so tuple construction runs in parallel."""

    def __init__(self, in_dataset, out_dataset, noise_dataset, roles, is_hierarchical, length=None):
        self.roles = check_roles(roles)
        if "c-" in self.roles and not is_hierarchical:
            raise ValueError("role 'c-' needs a hierarchical (coarse-labelled) inlier set")
        if "f-" in self.roles and "neg" in self.roles:
            raise ValueError("use either 'f-' or 'neg', not both")
        self.args = (in_dataset, out_dataset, noise_dataset)
        self.hier = is_hierarchical
        idx = in_dataset.fine_label_indices if is_hierarchical else in_dataset.label_indices
        self.labels = sorted(idx.keys())
        self.length = length or len(in_dataset)

    def __len__(self):
        return self.length

    def __getitem__(self, i):
        label = self.labels[i % len(self.labels)]
        X, yf, yc = sample_tuple(*self.args, self.roles, self.hier, label)
        return X, torch.tensor(yf, dtype=torch.long), torch.tensor(yc, dtype=torch.long)


def worker_init(worker_id):
    """DataLoader worker seed: distinct python/numpy RNG streams per worker."""
    seed = torch.initial_seed() % 2**32
    random.seed(seed); np.random.seed(seed)
