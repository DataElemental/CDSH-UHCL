"""Experiment assembly: builds datasets, loaders, model and tuple roles from a config dict; checkpoint save/load."""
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
from .loss import FULL_ROLES, check_roles
from .data import *
from .model import SmallResNet


def build_experiment(cfg):
    """
    Construct the datasets and model, but do NOT train anything.

    This function is shared by:
        - training
        - evaluation
    """

    device = cfg["device"]

    # =========================================================
    # 1. Transforms
    # =========================================================

    ttr = get_transforms(
        cfg["inlier_dataset"],
        "train"
    )

    tte = get_transforms(
        cfg["inlier_dataset"],
        "test"
    )

    # =========================================================
    # 2. Inlier dataset
    # =========================================================

    if cfg["inlier_dataset"] == "cifar100":

        in_train = CIFAR100Hierarchy(
            "./data",
            train=True,
            transform=ttr,
            download=True
        )

        in_test = CIFAR100Hierarchy(
            "./data",
            train=False,
            transform=tte,
            download=True
        )

        is_hierarchical = True

    elif cfg["inlier_dataset"] == "cifar10":

        in_train = CIFAR10Indexed(
            "./data",
            train=True,
            transform=ttr,
            download=True
        )

        in_test = CIFAR10Indexed(
            "./data",
            train=False,
            transform=tte,
            download=True
        )

        is_hierarchical = False

    else:

        raise ValueError(
            f"Unsupported inlier_dataset: "
            f"{cfg['inlier_dataset']}"
        )

    roles = check_roles(cfg.get("roles") or FULL_ROLES)
    if "c-" in roles and not is_hierarchical:
        raise ValueError("role 'c-' needs a coarse-labelled inlier set (cifar100)")
    N_levels_uhcl = len(roles)
    embed_dim = cfg["embed_dim"]
    depth = cfg.get("depth", 18)

    # =========================================================
    # 3. Training OOD dataset
    # =========================================================

    print(
    f"Training OOD dataset: "
    f"{cfg['outlier_dataset']}"
    )

    if cfg["outlier_dataset"] == "svhn":

        out_train = datasets.SVHN(
            "./data",
            split="train",
            transform=ttr,
            download=True
        )

        out_test = datasets.SVHN(
            "./data",
            split="test",
            transform=tte,
            download=True
        )


    elif cfg["outlier_dataset"] == "cifar10":

        out_train = datasets.CIFAR10(
            "./data",
            train=True,
            transform=ttr,
            download=True
        )

        out_test = datasets.CIFAR10(
            "./data",
            train=False,
            transform=tte,
            download=True
        )


    elif cfg["outlier_dataset"] == "both":

        print(
            "Using CIFAR-10 + SVHN jointly as OOD."
        )

        # -----------------------------------------------------
        # CIFAR-10
        # -----------------------------------------------------

        cifar10_train = datasets.CIFAR10(
            "./data",
            train=True,
            transform=ttr,
            download=True
        )

        cifar10_test = datasets.CIFAR10(
            "./data",
            train=False,
            transform=tte,
            download=True
        )

        # -----------------------------------------------------
        # SVHN
        # -----------------------------------------------------

        svhn_train = datasets.SVHN(
            "./data",
            split="train",
            transform=ttr,
            download=True
        )

        svhn_test = datasets.SVHN(
            "./data",
            split="test",
            transform=tte,
            download=True
        )

        # -----------------------------------------------------
        # Balance the TRAINING OOD distributions
        #
        # CIFAR-10 has 50k training images while SVHN has more.
        # We use the same number from each.
        # -----------------------------------------------------

        n = min(
            len(cifar10_train),
            len(svhn_train)
        )

        rng = np.random.default_rng(42)

        cifar10_idx = rng.choice(
            len(cifar10_train),
            size=n,
            replace=False
        )

        svhn_idx = rng.choice(
            len(svhn_train),
            size=n,
            replace=False
        )

        cifar10_train = torch.utils.data.Subset(
            cifar10_train,
            cifar10_idx
        )

        svhn_train = torch.utils.data.Subset(
            svhn_train,
            svhn_idx
        )

        # -----------------------------------------------------
        # Combined OOD training dataset
        # -----------------------------------------------------

        out_train = torch.utils.data.ConcatDataset([
            cifar10_train,
            svhn_train,
        ])

        # -----------------------------------------------------
        # Keep the FULL test sets
        # -----------------------------------------------------

        out_test = torch.utils.data.ConcatDataset([
            cifar10_test,
            svhn_test,
        ])

        print(
            f"CIFAR-10 training OOD samples: {n}"
        )

        print(
            f"SVHN training OOD samples: {n}"
        )

        print(
            f"Combined OOD training samples: "
            f"{len(out_train)}"
        )

        print(
            f"Combined OOD test samples: "
            f"{len(out_test)}"
        )


    elif cfg["outlier_dataset"] == "cifar100":

        out_train = CIFAR100Hierarchy(
            "./data",
            train=True,
            transform=ttr,
            download=True
        )

        out_test = CIFAR100Hierarchy(
            "./data",
            train=False,
            transform=tte,
            download=True
        )


    else:

        raise ValueError(
            f"Unsupported outlier_dataset: "
            f"{cfg['outlier_dataset']}"
        )

    # =========================================================
    # 4. Noise datasets
    # =========================================================

    in_channels = (
        1
        if cfg["inlier_dataset"]
        in ["mnist", "fashionmnist", "emnist"]
        else 3
    )

    image_size = IMG_SIZE.get(
        cfg["inlier_dataset"],
        32
    )

    noise_train = RandomNoiseDataset(
        len(in_train),
        (
            in_channels,
            image_size,
            image_size
        ),
        kind=cfg.get("noise_type", "uniform")
    )

    noise_test = RandomNoiseDataset(
        len(in_test),
        (
            in_channels,
            image_size,
            image_size
        ),
        kind=cfg.get("noise_type", "uniform")
    )

    # =========================================================
    # 5. Model
    # =========================================================

    print(
        f"Initializing SmallResNet-{depth} "
        f"with pretrained={cfg['pretrained']}"
    )

    model = SmallResNet(
        embed_dim=embed_dim,
        in_channels=in_channels,
        pretrained=cfg["pretrained"],
        depth=depth,
        num_classes=3,
    ).to(device)

    # =========================================================
    # 6. Dataset-specific classification heads
    # =========================================================

    if cfg["inlier_dataset"] == "cifar100":

        model.coarse_head = nn.Linear(
            embed_dim,
            20
        ).to(device)

        model.fine_head = nn.Linear(
            embed_dim,
            100
        ).to(device)

    elif cfg["inlier_dataset"] == "cifar10":

        model.inlier_head = nn.Linear(
            embed_dim,
            10
        ).to(device)

    return {
        "model": model,

        "in_train": in_train,
        "in_test": in_test,

        "out_train": out_train,
        "out_test": out_test,

        "noise_train": noise_train,
        "noise_test": noise_test,

        "is_hierarchical": is_hierarchical,
        "roles": roles,
        "N_levels_uhcl": N_levels_uhcl,
        "embed_dim": embed_dim,
        "depth": depth,
    }



# =============================================================
# Checkpoint helpers
# =============================================================

def depth_from_state_dict(state_dict):
    """Infer ResNet depth (18 or 50) from the projector input width."""
    width = state_dict["projector.2.weight"].shape[1]
    return {512: 18, 2048: 50}[width]


def save_checkpoint(model, path, cfg=None, depth=None):
    """Save the model state dict (and config/depth for reloading)."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    torch.save({"model": model.state_dict(), "depth": depth, "config": cfg}, path)


def load_checkpoint(model, path, device, depth):
    """Load either a new-format dict or a legacy raw state_dict.

    Raises a readable error if the checkpoint backbone depth does not match
    the model being built (e.g. a ResNet-50 checkpoint into ResNet-18).
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    obj = torch.load(path, map_location=device)
    state = obj["model"] if isinstance(obj, dict) and "model" in obj else obj
    ckpt_depth = depth_from_state_dict(state)
    if ckpt_depth != depth:
        raise ValueError(
            f"Checkpoint {path} is a ResNet-{ckpt_depth} model but the config "
            f"builds ResNet-{depth}. Set cfg['depth']={ckpt_depth} or use a "
            f"ResNet-{depth} checkpoint."
        )
    model.load_state_dict(state)
    return model
