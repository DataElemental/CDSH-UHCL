"""UHCL training loop.

Per step: a batch of cfg batch_size tuples from TupleDataset -> one forward pass over all B*N images -> UHCL on the
L2-normalised embeddings [B, N, D] + aux_weight * auxiliary cross-entropy. Adam (lr, weight_decay) with cosine
annealing from lr to min_lr over cfg epochs (stepped once per epoch). The checkpoint <ckpt_dir>/<experiment>_last.pth
is written every 10 epochs and at the end (overwritten each time).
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
from .experiment import build_experiment, load_checkpoint, save_checkpoint
from .loss import level_margins, uhcl
from .sampler import TupleDataset, worker_init


def train(cfg):
    """Train one UHCL model from cfg (see docs/CONFIG.md). Does not evaluate; returns the model, the datasets,
    the per-epoch history (uhcl_loss, aux_loss, lr) and the final checkpoint path."""

    device = cfg["device"]

    exp = build_experiment(cfg)

    model = exp["model"]
    in_train = exp["in_train"]
    in_test = exp["in_test"]
    out_train = exp["out_train"]
    out_test = exp["out_test"]
    noise_train = exp["noise_train"]
    noise_test = exp["noise_test"]

    roles = exp["roles"]
    print("UHCL roles:", roles, "margins:", {j: round(a, 4) for j, a in level_margins(roles, cfg["alpha"], cfg["alpha_decay"], cfg.get("margin_mode", "position"), cfg.get("margin_budget", 1.0)).items()})
    is_hierarchical = exp["is_hierarchical"]
    embed_dim = exp["embed_dim"]

    # =========================================================
    # Load checkpoint if requested
    # =========================================================

    resume_path = cfg.get(
        "resume_ckpt_path",
        None
    )

    if resume_path is not None:

        load_checkpoint(model, resume_path, device, exp["depth"])
        print(f"Loaded checkpoint: {resume_path}")

    # =========================================================
    # Training
    # =========================================================

    epochs = cfg["epochs"]

    if epochs <= 0:

        raise ValueError(
            "train() requires cfg['epochs'] > 0.\n"
            "For evaluation of an existing model, use "
            "evaluate_checkpoint() instead."
        )

    # ---------------------------------------------------------
    # Optimizer
    # ---------------------------------------------------------

    opt = torch.optim.Adam(
        model.parameters(),
        lr=cfg["lr"],
        weight_decay=cfg["weight_decay"]
    )

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt,
        T_max=epochs,
        eta_min=cfg["min_lr"]
    )

    # ---------------------------------------------------------
    # Main loader
    # ---------------------------------------------------------

    nw = cfg.get("sampler_workers", 6)
    main_loader = DataLoader(
        TupleDataset(in_train, out_train, noise_train, roles, is_hierarchical, corrupt=cfg.get("corrupt")),
        batch_size=cfg["batch_size"],
        shuffle=True,
        drop_last=True,
        num_workers=nw,
        worker_init_fn=worker_init,
        persistent_workers=nw > 0,
        prefetch_factor=4 if nw > 0 else None,
        pin_memory=True,
    )

    # =========================================================
    # Main training loop
    # =========================================================

    history = []

    for ep in range(epochs):

        model.train()

        epoch_loss = 0.0
        epoch_aux = 0.0
        batch_count = 0

        pbar = tqdm(
            main_loader,
            desc=f"Epoch {ep + 1}/{epochs}"
        )

        for X, y_fine, y_coarse in pbar:

            X = X.to(device, non_blocking=True)
            y_fine = y_fine.to(device)
            y_coarse = y_coarse.to(device)

            if X.size(0) == 0:

                print(
                    "Warning: empty batch. Skipping."
                )

                continue

            # -------------------------------------------------
            # Forward
            # -------------------------------------------------

            B, N_levels, C, H, W = X.shape
            n_in = y_fine.shape[1]  # number of inlier positions; they are the first n_in positions of every tuple

            X = X.view(
                B * N_levels,
                C,
                H,
                W
            )

            Z_all, logits_all = model(X)   # Z_all: L2-normalised embeddings; logits_all: RAW projector output z

            Z_all = Z_all.view(
                B,
                N_levels,
                -1
            )

            logits_all = logits_all.view(
                B,
                N_levels,
                -1
            )

            # -------------------------------------------------
            # UHCL
            # -------------------------------------------------

            uhcl_loss = uhcl(
                Z_all,
                roles=roles,
                alpha_base=cfg["alpha"],
                alpha_decay=cfg["alpha_decay"],
                margin_mode=cfg.get("margin_mode", "position"),
                margin_budget=cfg.get("margin_budget", 1.0),
                device=device
            )

            # -------------------------------------------------
            # Auxiliary classification (D+CE): CE of fine_head and coarse_head on the raw projector output z of
            # every inlier position. It is computed in every run but enters the loss only through aux_weight, so
            # with aux_weight = 0 (all configurations except D+CE) the heads receive no gradient.
            # -------------------------------------------------

            if cfg["inlier_dataset"] == "cifar100":

                inlier_embs = (
                    logits_all[:, :n_in, :]
                    .reshape(-1, embed_dim)
                )

                fine_labels = (
                    y_fine[:, :n_in]
                    .reshape(-1)
                    .long()
                )

                coarse_labels = (
                    y_coarse[:, :n_in]
                    .reshape(-1)
                    .long()
                )

                fine_logits = model.fine_head(
                    inlier_embs
                )

                coarse_logits = model.coarse_head(
                    inlier_embs
                )

                fine_loss = F.cross_entropy(
                    fine_logits,
                    fine_labels
                )

                coarse_loss = F.cross_entropy(
                    coarse_logits,
                    coarse_labels
                )

                aux_loss = (
                    fine_loss + coarse_loss
                )

            else:

                inlier_embs = (
                    logits_all[:, :n_in, :]
                    .reshape(-1, embed_dim)
                )

                class_labels = (
                    y_fine[:, :n_in]
                    .reshape(-1)
                    .long()
                )

                inlier_logits = model.inlier_head(
                    inlier_embs
                )

                aux_loss = F.cross_entropy(
                    inlier_logits,
                    class_labels
                )

            # -------------------------------------------------
            # Total loss
            # -------------------------------------------------

            total_loss = (
                uhcl_loss
                + cfg["aux_weight"] * aux_loss
            )

            # -------------------------------------------------
            # Optimization
            # -------------------------------------------------

            opt.zero_grad()

            total_loss.backward()

            opt.step()

            # -------------------------------------------------
            # Statistics
            # -------------------------------------------------

            epoch_loss += uhcl_loss.item()
            epoch_aux += aux_loss.item()
            batch_count += 1

            pbar.set_postfix({
                "UHCL": f"{uhcl_loss.item():.4f}",
                "Aux": f"{aux_loss.item():.4f}"
            })

        scheduler.step()

        if batch_count > 0:
            avg_loss = (
                epoch_loss / batch_count
            )
        else:
            avg_loss = float("nan")

        current_lr = (
            opt.param_groups[0]["lr"]
        )

        print(
            f"Epoch {ep + 1}/{epochs} "
            f"- UHCL: {avg_loss:.6f} "
            f"- LR: {current_lr:.6e}"
        )

        history.append({"epoch": ep + 1, "uhcl_loss": avg_loss, "aux_loss": epoch_aux / max(batch_count, 1), "lr": current_lr})

        # -----------------------------------------------------
        # Periodic checkpoint
        # -----------------------------------------------------

        if (ep + 1) % 10 == 0:

            os.makedirs(
                cfg["ckpt_dir"],
                exist_ok=True
            )

            path = os.path.join(
                cfg["ckpt_dir"],
                f"{cfg['experiment_name']}_last.pth"
            )

            save_checkpoint(model, path, cfg, exp["depth"])

            print(
                f"Checkpoint saved: {path}"
            )

    # =========================================================
    # Final checkpoint
    # =========================================================

    os.makedirs(
        cfg["ckpt_dir"],
        exist_ok=True
    )

    final_path = os.path.join(
        cfg["ckpt_dir"],
        f"{cfg['experiment_name']}_last.pth"
    )

    save_checkpoint(model, final_path, cfg, exp["depth"])

    print(
        "\nTraining complete."
    )

    print(
        f"Final checkpoint: {final_path}"
    )

    model.eval()

    return {
        "model": model,
        "in_train": in_train,
        "in_test": in_test,
        "out_train": out_train,
        "out_test": out_test,
        "noise_train": noise_train,
        "noise_test": noise_test,
        "history": history,
        "checkpoint": final_path,
    }
