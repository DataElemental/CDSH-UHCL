"""Plotting and reporting helpers for evaluation results (figures, confusion matrices, embedding scatter plots, result files)."""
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
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from .evaluate import *
from .evaluate import _classification_metrics


import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.decomposition import PCA
from sklearn.manifold import TSNE


def _publication_style():
    plt.rcParams.update({
        "figure.dpi": 120,
        "savefig.dpi": 300,
        "font.size": 11,
        "axes.titlesize": 14,
        "axes.labelsize": 12,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "legend.fontsize": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "grid.alpha": 0.25,
    })


def save_publication_figure(fig, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(
        path,
        dpi=300,
        bbox_inches="tight",
        facecolor="white",
    )
    plt.close(fig)


def save_manuscript_results(results, output_dir):
    """Save only paper-facing metrics. No trajectory data is stored here."""
    path = os.path.join(output_dir, "manuscript_results.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    return path


def manuscript_result_tables(results):
    """Return compact DataFrames for notebook display."""
    rep_order = [
        ("KNN", "Fine", "knn_fine"),
        ("Linear", "Fine", "linear_fine"),
        ("Angular", "Fine", "angular_fine"),
        ("KNN", "Coarse", "knn_coarse"),
        ("Linear", "Coarse", "linear_coarse"),
        ("Angular", "Coarse", "angular_coarse"),
    ]

    rep_rows = []
    for probe, level, key in rep_order:
        m = results["representation"][key]
        rep_rows.append({
            "Probe": probe,
            "Level": level,
            "Accuracy": m["accuracy"],
            "Macro F1": m["f1_macro"],
        })

    inlier_rows = []
    for level in ["fine", "coarse"]:
        if level in results["inlier_classification"]:
            m = results["inlier_classification"][level]
            inlier_rows.append({
                "Level": level.capitalize(),
                "Accuracy": m["accuracy"],
                "Macro F1": m["f1_macro"],
            })

    ood_rows = []
    for name in ["CIFAR10", "SVHN"]:
        d = results["ood"][name]
        g = d["generic_ood_score"]
        s = d["specific_outlier_probability_score"]
        t = results["three_class"][name]
        ood_rows.append({
            "Dataset": name,
            "Relation": d["relation"],
            "Seen": d["seen_during_probe_training"],
            "AUROC": g["AUROC"],
            "AUPR-OOD": g["AUPR_OOD"],
            "FPR@95": g["FPR_at_95_OOD_recall"],
            "P(outlier) AUROC": s["AUROC"],
            "3-class Accuracy": t["accuracy"],
            "3-class Macro F1": t["f1_macro"],
        })

    noise_rows = []
    for name in ["CIFAR10", "SVHN"]:
        m = results["noise"][name]
        noise_rows.append({
            "Dataset": name,
            "AUROC": m["AUROC"],
            "AUPR-OOD": m["AUPR_OOD"],
            "FPR@95": m["FPR_at_95_OOD_recall"],
        })

    return {
        "representation": pd.DataFrame(rep_rows),
        "inlier_classification": pd.DataFrame(inlier_rows),
        "ood": pd.DataFrame(ood_rows),
        "noise": pd.DataFrame(noise_rows),
    }


def display_manuscript_results(results):
    tables = manuscript_result_tables(results)
    for title, table in tables.items():
        print(f"\n{title.replace('_', ' ').title()}")
        try:
            from IPython.display import display
            display(table.round(4))
        except Exception:
            print(table.round(4).to_string(index=False))
    return tables



def plot_representation_results(results, output_dir):
    _publication_style()
    rep = results["representation"]

    probes = ["KNN", "Linear", "Angular"]
    fine = [
        rep["knn_fine"]["accuracy"],
        rep["linear_fine"]["accuracy"],
        rep["angular_fine"]["accuracy"],
    ]
    coarse = [
        rep["knn_coarse"]["accuracy"],
        rep["linear_coarse"]["accuracy"],
        rep["angular_coarse"]["accuracy"],
    ]

    x = np.arange(len(probes))
    width = 0.36
    fig, ax = plt.subplots(figsize=(8.5, 5.0))
    ax.bar(x - width / 2, fine, width, label="Fine-grained")
    ax.bar(x + width / 2, coarse, width, label="Coarse-grained")

    ax.set_ylabel("Accuracy")
    ax.set_ylim(0, 1)
    ax.set_xticks(x)
    ax.set_xticklabels(probes)
    ax.set_title("CIFAR-100 Frozen-Representation Classification")
    ax.grid(axis="y")
    ax.legend(frameon=False)
    fig.tight_layout()

    save_publication_figure(
        fig,
        os.path.join(output_dir, "representation_probe_comparison.png"),
    )



def plot_ood_results(results, output_dir):
    _publication_style()

    datasets = ["CIFAR10", "SVHN"]
    labels = ["CIFAR-10\nNear OOD", "SVHN\nFar OOD"]
    metrics = [
        ("AUROC", "AUROC"),
        ("AUPR_OOD", "AUPR-OOD"),
        ("FPR_at_95_OOD_recall", "FPR@95"),
    ]

    x = np.arange(len(datasets))
    width = 0.25
    fig, ax = plt.subplots(figsize=(9, 5.5))

    for i, (key, label) in enumerate(metrics):
        values = [
            results["ood"][dataset]["generic_ood_score"][key]
            for dataset in datasets
        ]
        ax.bar(x + (i - 1) * width, values, width, label=label)

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1)
    ax.set_title("OOD Detection on Near and Far OOD")
    ax.grid(axis="y")
    ax.legend(frameon=False)
    fig.tight_layout()

    save_publication_figure(
        fig,
        os.path.join(output_dir, "near_far_ood_comparison.png"),
    )



def plot_three_class_confusion_matrices(results, output_dir):
    _publication_style()
    labels = ["Inlier", "OOD", "Noise"]
    names = [name for name in ["CIFAR10", "SVHN"] if name in results["three_class"]]
    if not names:
        return

    fig, axes = plt.subplots(
        1, len(names), figsize=(5.2 * len(names), 4.8), squeeze=False
    )
    axes = axes.ravel()

    for ax, name in zip(axes, names):
        cm = np.asarray(results["three_class"][name]["confusion_matrix"], dtype=float)
        row_sums = cm.sum(axis=1, keepdims=True)
        norm = np.divide(cm, row_sums, out=np.zeros_like(cm), where=row_sums != 0)
        im = ax.imshow(norm)

        ax.set_xticks(np.arange(3))
        ax.set_yticks(np.arange(3))
        ax.set_xticklabels(labels)
        ax.set_yticklabels(labels)
        ax.set_xlabel("Predicted class")
        ax.set_ylabel("True class")
        ax.set_title(name)

        for i in range(3):
            for j in range(3):
                ax.text(j, i, f"{norm[i, j]:.2f}", ha="center", va="center")

        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Row-normalized fraction")

    fig.suptitle("Three-Class Inlier / OOD / Noise Classification")
    fig.tight_layout()
    save_publication_figure(
        fig,
        os.path.join(output_dir, "three_class_confusion_matrices.png"),
    )


def plot_inlier_classification_results(results, output_dir):
    _publication_style()
    levels = [level for level in ["fine", "coarse"] if level in results["inlier_classification"]]
    if not levels:
        return

    x = np.arange(len(levels))
    width = 0.36
    accuracy = [results["inlier_classification"][l]["accuracy"] for l in levels]
    f1 = [results["inlier_classification"][l]["f1_macro"] for l in levels]

    fig, ax = plt.subplots(figsize=(7.5, 5.0))
    ax.bar(x - width / 2, accuracy, width, label="Accuracy")
    ax.bar(x + width / 2, f1, width, label="Macro F1")
    ax.set_xticks(x)
    ax.set_xticklabels([l.capitalize() for l in levels])
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1)
    ax.set_title("CIFAR-100 Inlier Classification")
    ax.grid(axis="y")
    ax.legend(frameon=False)
    fig.tight_layout()

    save_publication_figure(
        fig,
        os.path.join(output_dir, "inlier_classification_results.png"),
    )



def save_noise_trajectory_results(trajectory_results, output_dir):
    """Save trajectory metrics outside manuscript_results.json."""
    os.makedirs(output_dir, exist_ok=True)
    json_path = os.path.join(output_dir, "noise_trajectory.json")
    csv_path = os.path.join(output_dir, "noise_trajectory.csv")

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(trajectory_results, f, indent=2)

    pd.DataFrame(trajectory_results).to_csv(csv_path, index=False)
    return json_path, csv_path


def run_noise_trajectory_evaluation(cfg, exp):
    """
    Run the progressive clean -> noise trajectory independently
    from the manuscript result evaluation.
    """
    model = exp["model"]
    device = cfg["device"]
    batch_size = cfg.get("eval_batch_size", 256)

    print("\nPreparing 3-class probe for auxiliary noise trajectory...")

    in_train_z, _, _, _ = extract_eval_features(
        exp["in_train"], model, device,
        batch_size=batch_size, hierarchical=True,
    )
    out_train_z, _, _, _ = extract_eval_features(
        exp["out_train"], model, device,
        batch_size=batch_size, hierarchical=False,
    )
    noise_train_z, _, _, _ = extract_eval_features(
        exp["noise_train"], model, device,
        batch_size=batch_size, hierarchical=False,
    )

    probe = fit_three_class_probe(
        in_features=in_train_z,
        out_features=out_train_z,
        noise_features=noise_train_z,
        device=device,
        epochs=cfg.get("three_class_probe_epochs", 10),
        batch_size=batch_size,
        lr=cfg.get("three_class_probe_lr", 1e-3),
    )

    trajectory = evaluate_noise_trajectory(
        model=model,
        inlier_test_set=exp["in_test"],
        device=device,
        three_class_probe=probe,
        num_samples=cfg.get("noise_trajectory_samples", 2000),
        steps=cfg.get("noise_trajectory_steps", 10),
        batch_size=batch_size,
        final_alpha_bar=cfg.get("noise_trajectory_final_alpha_bar", 0.0),
        seed=cfg.get("noise_trajectory_seed", 42),
        noise_kind=cfg.get("noise_trajectory_kind", cfg.get("noise_type", "uniform")),
    )

    return trajectory


def plot_noise_trajectory(trajectory_results, output_dir):
    """Auxiliary figures. Not part of manuscript_results.json."""
    _publication_style()
    steps = np.asarray(trajectory_results["step"])
    x = 1.0 - np.asarray(trajectory_results["alpha_bar"], dtype=float)  # noise power share

    fig, ax = plt.subplots(figsize=(8, 5.2))
    ax.plot(x, trajectory_results["mean_p_inlier"], marker="o", linewidth=2, label="P(Inlier)")
    ax.plot(x, trajectory_results["mean_p_outlier"], marker="s", linewidth=2, label="P(Outlier)")
    ax.plot(x, trajectory_results["mean_p_noise"], marker="^", linewidth=2, label="P(Noise)")
    ax.set_xlabel("Noise power share (1 - alpha_bar)")
    ax.set_ylabel("Mean classifier probability")
    ax.set_ylim(0, 1)
    ax.set_xlim(0, 1)
    ax.set_title("Progressive Inlier / OOD / Noise Classification")
    ax.grid(axis="both")
    ax.legend(frameon=False)
    fig.tight_layout()
    save_publication_figure(
        fig, os.path.join(output_dir, "progressive_noise_rejection.png")
    )

    fig, ax = plt.subplots(figsize=(8, 5.2))
    ax.plot(
        x,
        trajectory_results["mean_clean_cosine_similarity"],
        marker="o", linewidth=2.2,
    )
    ax.set_xlabel("Noise power share (1 - alpha_bar)")
    ax.set_ylabel("Cosine similarity to clean embedding")
    ax.set_ylim(-1, 1)
    ax.set_xlim(0, 1)
    ax.set_title("Embedding Similarity Under Progressive Noise")
    ax.grid(axis="both")
    fig.tight_layout()
    save_publication_figure(
        fig, os.path.join(output_dir, "embedding_similarity_noise_trajectory.png")
    )

    fine = np.asarray(trajectory_results["fine_accuracy"], dtype=float)
    if not np.all(np.isnan(fine)):  # head-based accuracy removed; skip when unavailable
        fig, ax = plt.subplots(figsize=(8, 5.2))
        coarse = np.asarray(trajectory_results["coarse_accuracy"], dtype=float)
        ax.plot(x, fine, marker="o", linewidth=2, label="Fine classification")
        ax.plot(x, coarse, marker="s", linewidth=2, label="Coarse classification")
        ax.set_xlabel("Noise power share (1 - alpha_bar)")
        ax.set_ylabel("Classification accuracy")
        ax.set_ylim(0, 1)
        ax.set_xlim(0, 1)
        ax.set_title("CIFAR-100 Classification Under Progressive Noise")
        ax.grid(axis="y")
        ax.legend(frameon=False)
        fig.tight_layout()
        save_publication_figure(
            fig, os.path.join(output_dir, "semantic_robustness_noise_trajectory.png")
        )


def _sample_indices(n, max_samples, rng):
    if n <= max_samples:
        return np.arange(n)
    return rng.choice(n, size=max_samples, replace=False)


def _fit_2d_embedding(features, method="tsne", random_state=42, perplexity=30):
    """PCA -> 2D or PCA(50) -> t-SNE for stable visualization."""
    features = np.asarray(features, dtype=np.float32)

    if features.shape[0] < 3:
        raise ValueError("Need at least 3 samples for embedding visualization.")

    if method.lower() == "pca":
        return PCA(n_components=2, random_state=random_state).fit_transform(features)

    n_pca = min(50, features.shape[1], features.shape[0] - 1)
    reduced = PCA(n_components=n_pca, random_state=random_state).fit_transform(features)
    perplexity = min(perplexity, max(5, (features.shape[0] - 1) // 3))

    return TSNE(
        n_components=2,
        perplexity=perplexity,
        init="pca",
        learning_rate="auto",
        max_iter=1000,
        random_state=random_state,
    ).fit_transform(reduced)


def _scatter_labeled(ax, xy, labels, title, colorbar_label=None, cmap="turbo"):
    labels = np.asarray(labels)
    sc = ax.scatter(
        xy[:, 0], xy[:, 1],
        c=labels,
        s=10,
        alpha=0.65,
        linewidths=0,
        cmap=cmap,
    )
    ax.set_title(title)
    ax.set_xlabel("Embedding dimension 1")
    ax.set_ylabel("Embedding dimension 2")
    if colorbar_label is not None:
        cbar = ax.figure.colorbar(sc, ax=ax, fraction=0.046, pad=0.04)
        cbar.set_label(colorbar_label)
    ax.grid(alpha=0.15)


def _scatter_cdsh(ax, xy, labels):
    labels = np.asarray(labels)
    class_names = ["Inlier", "OOD", "Noise"]
    markers = ["o", "s", "^"]
    for class_id, (name, marker) in enumerate(zip(class_names, markers)):
        mask = labels == class_id
        ax.scatter(
            xy[mask, 0], xy[mask, 1],
            s=12,
            alpha=0.65,
            marker=marker,
            label=name,
            linewidths=0,
        )
    ax.set_title("C_DSH: Inlier / OOD / Noise")
    ax.set_xlabel("Embedding dimension 1")
    ax.set_ylabel("Embedding dimension 2")
    ax.grid(alpha=0.15)
    ax.legend(frameon=False)


def collect_embedding_visualization_data(cfg, exp, max_inlier=3000, max_per_cdsh_class=1000, seed=42):
    """
    Collect frozen UHCL embeddings for publication visualization.

    The primary embedding is model output `z` (not the classifier-head feature).
    """
    model = exp["model"]
    device = cfg["device"]
    batch_size = cfg.get("eval_batch_size", 256)
    rng = np.random.default_rng(seed)

    test_transform = get_transforms("cifar100", "test")
    cifar10_test = datasets.CIFAR10(
        "./data", train=False, transform=test_transform, download=True
    )
    svhn_test = datasets.SVHN(
        "./data", split="test", transform=test_transform, download=True
    )

    inlier_z, _, fine_labels, coarse_labels = extract_eval_features(
        exp["in_test"], model, device, batch_size=batch_size, hierarchical=True
    )
    cifar10_z, _, _, _ = extract_eval_features(
        cifar10_test, model, device, batch_size=batch_size, hierarchical=False
    )
    svhn_z, _, _, _ = extract_eval_features(
        svhn_test, model, device, batch_size=batch_size, hierarchical=False
    )
    noise_z, _, _, _ = extract_eval_features(
        exp["noise_test"], model, device, batch_size=batch_size, hierarchical=False
    )

    idx_inlier = _sample_indices(len(inlier_z), max_inlier, rng)
    fine_sample = fine_labels[idx_inlier]
    coarse_sample = coarse_labels[idx_inlier]
    inlier_features = inlier_z[idx_inlier]

    class_arrays = [inlier_z, np.concatenate([cifar10_z, svhn_z], axis=0), noise_z]
    sampled = []
    labels = []
    for class_id, arr in enumerate(class_arrays):
        idx = _sample_indices(len(arr), max_per_cdsh_class, rng)
        sampled.append(arr[idx])
        labels.append(np.full(len(idx), class_id, dtype=np.int64))

    cdsh_features = np.concatenate(sampled, axis=0)
    cdsh_labels = np.concatenate(labels, axis=0)

    return {
        "inlier_features": inlier_features,
        "fine_labels": fine_sample,
        "coarse_labels": coarse_sample,
        "cdsh_features": cdsh_features,
        "cdsh_labels": cdsh_labels,
    }


def plot_embedding_spaces(
    cfg,
    exp,
    output_dir,
    method="tsne",
    max_inlier=3000,
    max_per_cdsh_class=1000,
    seed=42,
):
    """
    Publication-quality embedding visualizations:

      1. CIFAR-100 inliers colored by fine class.
      2. The SAME CIFAR-100 projection colored by coarse class.
      3. Full C_DSH colored by Inlier / OOD / Noise.

    OOD combines CIFAR-10 and SVHN, matching the 3-class C_DSH definition.
    """
    data = collect_embedding_visualization_data(
        cfg,
        exp,
        max_inlier=max_inlier,
        max_per_cdsh_class=max_per_cdsh_class,
        seed=seed,
    )

    emb_dir = os.path.join(output_dir, "embeddings")
    os.makedirs(emb_dir, exist_ok=True)

    # One projection for both fine and coarse labels.
    inlier_xy = _fit_2d_embedding(
        data["inlier_features"], method=method, random_state=seed
    )

    fig, ax = plt.subplots(figsize=(8.5, 6.2))
    _scatter_labeled(
        ax,
        inlier_xy,
        data["fine_labels"],
        "CIFAR-100 Inlier Embedding — Fine Classes",
        colorbar_label="Fine-class ID",
    )
    fig.tight_layout()
    save_publication_figure(
        fig,
        os.path.join(emb_dir, "embedding_inliers_fine.png"),
    )

    fig, ax = plt.subplots(figsize=(8.5, 6.2))
    _scatter_labeled(
        ax,
        inlier_xy,
        data["coarse_labels"],
        "CIFAR-100 Inlier Embedding — Coarse Classes",
        colorbar_label="Coarse-class ID",
        cmap="tab20",
    )
    fig.tight_layout()
    save_publication_figure(
        fig,
        os.path.join(emb_dir, "embedding_inliers_coarse.png"),
    )

    cdsh_xy = _fit_2d_embedding(
        data["cdsh_features"], method=method, random_state=seed
    )
    fig, ax = plt.subplots(figsize=(8.5, 6.2))
    _scatter_cdsh(ax, cdsh_xy, data["cdsh_labels"])
    fig.tight_layout()
    save_publication_figure(
        fig,
        os.path.join(emb_dir, "embedding_cdsh_inlier_ood_noise.png"),
    )

    # Save coordinates separately so plots can be re-rendered without feature extraction.
    np.savez_compressed(
        os.path.join(emb_dir, "embedding_visualization_coordinates.npz"),
        inlier_xy=inlier_xy,
        fine_labels=data["fine_labels"],
        coarse_labels=data["coarse_labels"],
        cdsh_xy=cdsh_xy,
        cdsh_labels=data["cdsh_labels"],
    )

    return data
