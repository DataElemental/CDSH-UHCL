"""The Unified Hierarchical Contrastive Loss (UHCL): tuple roles, level margins (similarity budget) and the hinge loss over
the tuple similarity matrix (see Sec. 3 of the paper)."""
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
    """Validate a tuple-role list. Position 0 is the anchor, noise (if present) is last."""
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


# Rank of each role in the full 6-position CDSH tuple. With margin_mode="role" a role keeps the
# margin it has in the full tuple, so removing a level never changes the other levels' margins.
ROLE_RANK = {"f+": 1, "f-": 2, "c-": 3, "neg": 3, "ood": 4, "outlier": 4, "noise": 5}


def level_margins(roles, alpha_base=0.5, alpha_decay=0.5, mode="position"):
    """Margins alpha_j for positions j=1..N-1, as {j: alpha}.
    mode="role":     alpha(role) = alpha_base * decay**(5 - ROLE_RANK[role])  (fixed across configs)
    mode="position": alpha_j = alpha_base * decay**((N-1) - j)  (old behaviour; margins shift with N)
    Margins are rescaled if their sum exceeds 1 (similarity budget)."""
    roles = list(roles)
    N = len(roles)
    if mode == "position":
        alphas = {j: alpha_base * (alpha_decay ** ((N - 1) - j)) for j in range(1, N)}
    elif mode == "role":
        alphas = {j: alpha_base * (alpha_decay ** (5 - ROLE_RANK[roles[j]])) for j in range(1, N)}
    else:
        raise ValueError(f"margin_mode must be role|position, got {mode}")
    total = sum(alphas.values())
    if total > 1.0:
        alphas = {j: a / total for j, a in alphas.items()}
    return alphas


def uhcl(emb, roles=None, alpha_base=0.5, alpha_decay=0.5, device=None, margin_mode="position"):
    """
    Unified Hierarchical Contrastive Loss.

    emb:   [B, N, D] L2-normalised embeddings; position p holds the sample for roles[p].
    roles: list such as ["anchor","f+","f-","c-","ood","noise"] (default: full, N=6).
           N is taken from len(roles) and must match emb.shape[1].
    The noise orthogonality term relu(<z_anchor, z_noise>) is applied only if a
    'noise' role is present.
    """
    roles = check_roles(roles if roles is not None else FULL_ROLES)
    if device is None:
        device = emb.device
    B, N_emb, D = emb.shape
    N = len(roles)
    assert N_emb == N, f"emb has {N_emb} positions but roles has {N}: {roles}"

    S = torch.bmm(emb, emb.transpose(1, 2))  # [B, N, N]
    total_loss = torch.tensor(0.0, device=device)

    if "noise" in roles:
        total_loss = total_loss + F.relu(S[:, 0, roles.index("noise")]).mean()

    alpha_by_level = level_margins(roles, alpha_base, alpha_decay, margin_mode)

    hierarchy_loss = torch.tensor(0.0, device=device)
    for j in range(1, N):
        alpha_j = alpha_by_level[j]
        level_loss = torch.tensor(0.0, device=device)
        for i in range(0, j):
            partial_loss = torch.tensor(0.0, device=device)
            for k in range(i, j):
                positive_sim = S[:, i, j - 1]
                negative_sim = S[:, k, j]
                partial_loss = partial_loss + F.relu(negative_sim - positive_sim + alpha_j).mean()
            level_loss = level_loss + partial_loss / (j - i)
        hierarchy_loss = hierarchy_loss + level_loss / j

    return total_loss + hierarchy_loss
