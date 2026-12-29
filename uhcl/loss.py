"""Unified Hierarchical Contrastive Loss (UHCL).

A training tuple holds N samples ordered from the innermost level of the hierarchy to the outermost. The full CIFAR-100
tuple (N = 6) is

    position  0       1     2     3     4      5
    role      anchor  f+    f-    c-    ood    noise

    f+    another image of the anchor's fine class
    f-    an image of a different fine class in the anchor's coarse class
    c-    an image of a different coarse class
    ood   an image of the auxiliary outlier set (CIFAR-10 and/or SVHN)
    noise a uniform-noise image U[0,1)^(3x32x32)

With L2-normalised embeddings z_0..z_{N-1} and S_ij = <z_i, z_j>, the loss is

    L = sum_{j=1}^{N-1} (1/j) sum_{i=0}^{j-1} (1/(j-i)) sum_{k=i}^{j-1} max(S_kj - S_i,j-1 + alpha_j, 0)     (hinge part)
      + mean_b max(S_0,N-1, 0)                               (noise penalty, only when a 'noise' role is present)

averaged over the batch. Each hinge asks the level-j sample to be less similar to every earlier member k than the
level-(j-1) sample is to member i, by the margin alpha_j. For i = j-1 the reference is the self-similarity
S_j-1,j-1 = 1, so the fine positive is kept at least alpha_1 below the anchor's similarity with itself.

Margins: alpha_j = alpha_base * decay^(N-1-j) for j = 1..N-1, rescaled proportionally if their sum exceeds the budget
(1 by default). With alpha_base = decay = 0.5 and N = 6 (the setting of every reported run) alpha = 1/32, 1/16, 1/8,
1/4, 1/2 and no rescaling occurs. If every hinge of a tuple is zero, S_kj <= c_j = 1 - sum_{m<=j} alpha_m for all k < j.
"""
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


import torch
import torch.nn.functional as F

FULL_ROLES = ["anchor", "f+", "f-", "c-", "ood", "noise"]
INLIER_ROLES = ("anchor", "f+", "f-", "c-", "neg")
VALID_ROLES = INLIER_ROLES + ("ood", "noise", "outlier")


def check_roles(roles):
    """Validate a tuple-role list and return it as a list.

    Rules: at least 3 positions, only roles from VALID_ROLES, no duplicates, exactly one 'anchor' at position 0, and
    'noise' (if present) at the last position, where the noise penalty expects it.
    'neg' is a flat negative (any other fine class, configuration A); 'outlier' is an OOD image or a noise image,
    chosen at random per tuple (configuration E)."""
    roles = list(roles)
    if len(roles) < 3:
        raise ValueError(f"UHCL needs at least 3 positions, got {roles}")
    bad = [r for r in roles if r not in VALID_ROLES]
    if bad:
        raise ValueError(f"Unknown roles {bad}; valid: {VALID_ROLES}")
    if roles[0] != "anchor" or roles.count("anchor") != 1:
        raise ValueError("roles must start with exactly one 'anchor'")
    if len(set(roles)) != len(roles):
        raise ValueError(f"Duplicate roles in {roles}")
    if "noise" in roles and roles[-1] != "noise":
        raise ValueError("'noise' must be the last role")
    return roles


# Position of each role in the full 6-position tuple. Used only by margin_mode="role", in which a role keeps the margin it
# has in the full tuple when levels are removed. No reported run uses this mode.
ROLE_RANK = {"f+": 1, "f-": 2, "c-": 3, "neg": 3, "ood": 4, "outlier": 4, "noise": 5}


def level_margins(roles, alpha_base=0.5, alpha_decay=0.5, mode="position", budget=1.0):
    """Margins alpha_j of positions j = 1..N-1, returned as {j: alpha_j}.

    mode="position" (default; every reported run): alpha_j = alpha_base * alpha_decay**((N-1) - j). The margins depend
        only on the position, so a shorter tuple gives larger margins to its inner levels (flat N = 3: 0.25, 0.5).
    mode="role": alpha_j = alpha_base * alpha_decay**(5 - ROLE_RANK[roles[j]]), the margin the role has in the full
        6-position tuple, independent of N.
    If the margins sum to more than `budget` they are scaled by budget / sum, so that they sum to exactly `budget`
    (default 1.0). budget=None disables the rescaling."""
    roles = list(roles)
    N = len(roles)
    if mode == "position":
        alphas = {j: alpha_base * (alpha_decay ** ((N - 1) - j)) for j in range(1, N)}
    elif mode == "role":
        alphas = {j: alpha_base * (alpha_decay ** (5 - ROLE_RANK[roles[j]])) for j in range(1, N)}
    else:
        raise ValueError(f"margin_mode must be role|position, got {mode}")
    total = sum(alphas.values())
    if budget is not None and total > budget:
        alphas = {j: a * budget / total for j, a in alphas.items()}
    return alphas


def uhcl(emb, roles=None, alpha_base=0.5, alpha_decay=0.5, device=None, margin_mode="position", margin_budget=1.0):
    """UHCL of a batch of tuples (formula in the module docstring); returns a scalar tensor.

    emb:          [B, N, D] L2-normalised embeddings; emb[:, p] holds the sample of roles[p].
    roles:        tuple roles, e.g. ["anchor", "f+", "f-", "c-", "ood", "noise"] (default, N = 6); len(roles) must equal
                  emb.shape[1].
    alpha_base, alpha_decay, margin_mode, margin_budget: passed to level_margins().
    The noise penalty mean_b relu(S_0,noise) is added only if a 'noise' role is present. Each hinge term is averaged over
    the batch before the 1/(j-i) and 1/j weights are applied.
    """
    roles = check_roles(roles if roles is not None else FULL_ROLES)
    if device is None:
        device = emb.device
    B, N_emb, D = emb.shape
    N = len(roles)
    assert N_emb == N, f"emb has {N_emb} positions but roles has {N}: {roles}"

    S = torch.bmm(emb, emb.transpose(1, 2))  # [B, N, N] cosine similarities (emb is L2-normalised)
    total_loss = torch.tensor(0.0, device=device)

    if "noise" in roles:
        total_loss = total_loss + F.relu(S[:, 0, roles.index("noise")]).mean()

    alpha_by_level = level_margins(roles, alpha_base, alpha_decay, margin_mode, margin_budget)

    hierarchy_loss = torch.tensor(0.0, device=device)
    for j in range(1, N):
        alpha_j = alpha_by_level[j]
        level_loss = torch.tensor(0.0, device=device)
        for i in range(0, j):
            partial_loss = torch.tensor(0.0, device=device)
            for k in range(i, j):
                positive_sim = S[:, i, j - 1]   # reference: member i with the previous level (self-similarity if i = j-1)
                negative_sim = S[:, k, j]       # member k with the current level
                partial_loss = partial_loss + F.relu(negative_sim - positive_sim + alpha_j).mean()
            level_loss = level_loss + partial_loss / (j - i)
        hierarchy_loss = hierarchy_loss + level_loss / j

    return total_loss + hierarchy_loss
