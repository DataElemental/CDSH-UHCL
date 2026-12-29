"""Evaluation of a frozen embedding (evaluate_manuscript is the entry point used by run.py and baselines.py).

All scores use the L2-normalised projector output z.
  Inlier structure : kNN accuracy (k = knn_k, cosine, against the training embeddings), linear and cosine probes, each
                     at the fine (100-way) and coarse (20-way) level.
  Classifier-free  : prototype score = 1 - max cosine to the 100 fine-class mean directions of the training
  OOD scores         embeddings; kNN score = 1 - cosine to the k-th nearest training embedding. No outlier data, head
                     or probe is used. Internally (function and CSV column names) these are called "label_free";
                     note that the prototypes do use the fine labels of the training set.
  Probe-based      : a three-class linear probe (inlier / outlier / noise) on the frozen embedding; generic OOD
                     score = 1 - P(inlier). Its outlier class is fitted on cfg probe_ood (default: the backbone's
                     outlier set).
  Corruption       : evaluate_noise_trajectory mixes test images with one fixed noise image per sample.
OOD is the positive class in every AUROC / FPR@95 (FPR@95 = fraction of ID test images scored at or above the threshold
at which 95 % of the OOD images are detected).

Training-set embeddings (kNN bank, prototypes, probe training data) are extracted from exp["in_train"], which carries
the training augmentation of uhcl.data.get_transforms: one random augmented view per image, not the clean image. Test
images (CIFAR-100, CIFAR-10, SVHN) use the test transform (resize + normalisation).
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
from .data import get_transforms
from .experiment import build_experiment, load_checkpoint
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, average_precision_score, roc_curve)


import os
import json
import numpy as np

import torch
import torch.nn as nn
import torch.nn.functional as F

from torch.utils.data import DataLoader, TensorDataset

from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    roc_auc_score,
    average_precision_score,
    roc_curve,
)


# ============================================================
# Utility
# ============================================================

def _classification_metrics(y_true, y_pred):
    return {
        "accuracy": float(
            accuracy_score(y_true, y_pred)
        ),
        "precision_macro": float(
            precision_score(
                y_true,
                y_pred,
                average="macro",
                zero_division=0,
            )
        ),
        "recall_macro": float(
            recall_score(
                y_true,
                y_pred,
                average="macro",
                zero_division=0,
            )
        ),
        "f1_macro": float(
            f1_score(
                y_true,
                y_pred,
                average="macro",
                zero_division=0,
            )
        ),
    }


def _normalize_np(x):
    """
    Row-wise L2 normalization.
    """
    x = np.asarray(x, dtype=np.float32)

    norms = np.linalg.norm(
        x,
        axis=1,
        keepdims=True
    )

    norms[norms == 0] = 1.0

    return x / norms


# ============================================================
# Extract both representations from the model
# ============================================================

@torch.no_grad()
def extract_eval_features(
    dataset,
    model,
    device,
    batch_size=256,
    hierarchical=False,
):
    """
    Embeddings of every image of `dataset` (in order, no shuffling), with the model in its current mode.

    Returns (z, head_features, fine_labels, coarse_labels) as numpy arrays: z = L2-normalised projector output (used
    by every score and probe), head_features = raw projector output (returned but not used here), labels or None
    (coarse labels only if hierarchical=True and the dataset returns them).
    """

    model.eval()

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
    )

    all_z = []
    all_head_features = []

    all_fine_labels = []
    all_coarse_labels = []

    for batch in loader:

        # =====================================================
        # Unpack batch
        # =====================================================

        if not isinstance(batch, (list, tuple)):
            raise ValueError(
                "Expected dataset batch to be a tuple/list."
            )

        images = batch[0]

        # Fine labels
        if len(batch) >= 2:
            fine_labels = batch[1]
        else:
            fine_labels = None

        # Coarse labels
        if hierarchical and len(batch) >= 3:
            coarse_labels = batch[2]
        else:
            coarse_labels = None

        # =====================================================
        # Move images to device
        # =====================================================

        images = images.to(device)

        # =====================================================
        # Model forward
        # =====================================================

        z, head_features = model(images)

        # =====================================================
        # Store representations
        # =====================================================

        all_z.append(
            z.detach().cpu()
        )

        all_head_features.append(
            head_features.detach().cpu()
        )

        # =====================================================
        # Store fine labels
        # =====================================================

        if fine_labels is not None:

            if not torch.is_tensor(fine_labels):
                fine_labels = torch.as_tensor(
                    fine_labels
                )

            all_fine_labels.append(
                fine_labels.detach().cpu().long()
            )

        # =====================================================
        # Store coarse labels
        # =====================================================

        if coarse_labels is not None:

            if not torch.is_tensor(coarse_labels):
                coarse_labels = torch.as_tensor(
                    coarse_labels
                )

            all_coarse_labels.append(
                coarse_labels.detach().cpu().long()
            )

    # =========================================================
    # Concatenate
    # =========================================================

    if len(all_z) == 0:

        raise RuntimeError(
            "Dataset produced no batches."
        )

    z = torch.cat(
        all_z,
        dim=0
    ).numpy()

    head_features = torch.cat(
        all_head_features,
        dim=0
    ).numpy()

    # =========================================================
    # Labels
    # =========================================================

    if all_fine_labels:

        fine_labels = torch.cat(
            all_fine_labels,
            dim=0
        ).numpy()

    else:

        fine_labels = None

    if all_coarse_labels:

        coarse_labels = torch.cat(
            all_coarse_labels,
            dim=0
        ).numpy()

    else:

        coarse_labels = None

    return (
        z,
        head_features,
        fine_labels,
        coarse_labels,
    )
# ============================================================
# Linear probe
# ============================================================

class LinearProbe(nn.Module):

    def __init__(
        self,
        feature_dim,
        num_classes,
    ):
        super().__init__()

        self.fc = nn.Linear(
            feature_dim,
            num_classes
        )

    def forward(self, x):
        return self.fc(x)


# ============================================================
# Angular / cosine probe
# ============================================================

class AngularProbe(nn.Module):
    """
    Cosine classifier.

    logits = scale * cosine(z, w)

    No angular margin is added.
    """

    def __init__(
        self,
        feature_dim,
        num_classes,
        scale=30.0,
    ):
        super().__init__()

        self.weight = nn.Parameter(
            torch.empty(
                num_classes,
                feature_dim
            )
        )

        nn.init.xavier_uniform_(
            self.weight
        )

        self.scale = scale

    def forward(self, x):

        x = F.normalize(
            x,
            p=2,
            dim=1
        )

        w = F.normalize(
            self.weight,
            p=2,
            dim=1
        )

        cosine = x @ w.T

        return self.scale * cosine


# ============================================================
# Fit a representation probe
# ============================================================

def fit_representation_probe(
    train_features,
    train_labels,
    num_classes,
    device,
    probe_type="linear",
    epochs=100,
    batch_size=256,
    lr=1e-3,
    weight_decay=0.0,
):
    """
    Fit a probe while keeping the backbone completely frozen.
    """

    x = torch.from_numpy(
        np.asarray(train_features)
    ).float()

    y = torch.from_numpy(
        np.asarray(train_labels)
    ).long()

    feature_dim = x.shape[1]

    if probe_type == "linear":

        probe = LinearProbe(
            feature_dim,
            num_classes
        ).to(device)

    elif probe_type == "angular":

        probe = AngularProbe(
            feature_dim,
            num_classes
        ).to(device)

    else:
        raise ValueError(
            "probe_type must be "
            "'linear' or 'angular'"
        )

    dataset = TensorDataset(
        x,
        y
    )

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
    )

    optimizer = torch.optim.Adam(
        probe.parameters(),
        lr=lr,
        weight_decay=weight_decay,
    )

    criterion = nn.CrossEntropyLoss()

    probe.train()

    for epoch in range(epochs):

        total_loss = 0.0
        total_correct = 0
        total = 0

        for xb, yb in loader:

            xb = xb.to(device)
            yb = yb.to(device)

            logits = probe(xb)

            loss = criterion(
                logits,
                yb
            )

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += (
                loss.item() * yb.size(0)
            )

            pred = logits.argmax(
                dim=1
            )

            total_correct += (
                pred == yb
            ).sum().item()

            total += yb.size(0)

        if (
            epoch == 0
            or (epoch + 1) % 10 == 0
            or epoch == epochs - 1
        ):

            print(
                f"[{probe_type}] "
                f"Epoch {epoch + 1}/{epochs} "
                f"Loss={total_loss / total:.4f} "
                f"Acc={total_correct / total:.4f}"
            )

    return probe


@torch.no_grad()
def evaluate_representation_probe(
    probe,
    test_features,
    test_labels,
    device,
):
    probe.eval()

    x = torch.from_numpy(
        np.asarray(test_features)
    ).float().to(device)

    logits = probe(x)

    predictions = (
        logits
        .argmax(dim=1)
        .cpu()
        .numpy()
    )

    return (
        _classification_metrics(
            test_labels,
            predictions
        ),
        predictions
    )


# ============================================================
# KNN baseline
# ============================================================

def evaluate_knn(
    train_features,
    train_labels,
    test_features,
    test_labels,
    k=20,
):
    """
    Cosine KNN baseline.

    Only held-out test performance is treated as the
    manuscript metric.
    """

    train_features = _normalize_np(
        train_features
    )

    test_features = _normalize_np(
        test_features
    )

    knn = KNeighborsClassifier(
        n_neighbors=k,
        metric="cosine",
    )

    knn.fit(
        train_features,
        train_labels
    )

    predictions = knn.predict(
        test_features
    )

    metrics = _classification_metrics(
        test_labels,
        predictions
    )

    return metrics, predictions


# ============================================================
# Post-hoc three-class probe
# ============================================================

class ThreeClassProbe(nn.Module):
    """
    0 = Inlier
    1 = Outlier
    2 = Noise
    """

    def __init__(
        self,
        feature_dim,
    ):
        super().__init__()

        self.fc = nn.Linear(
            feature_dim,
            3
        )

    def forward(self, x):
        return self.fc(x)


def fit_three_class_probe(
    in_features,
    out_features,
    noise_features,
    device,
    epochs=10,
    batch_size=256,
    lr=1e-3,
):
    """
    Post-hoc 3-class evaluation probe.

    The three classes are explicitly balanced using the
    smallest dataset size.

    IMPORTANT:
    These are frozen features. The backbone is NOT updated.
    """

    n = min(
        len(in_features),
        len(out_features),
        len(noise_features)
    )

    if n == 0:
        raise RuntimeError(
            "One of the 3-class evaluation datasets is empty."
        )

    rng = np.random.default_rng(42)

    in_idx = rng.choice(
        len(in_features),
        n,
        replace=False
    )

    out_idx = rng.choice(
        len(out_features),
        n,
        replace=False
    )

    noise_idx = rng.choice(
        len(noise_features),
        n,
        replace=False
    )

    X = np.concatenate([
        in_features[in_idx],
        out_features[out_idx],
        noise_features[noise_idx],
    ], axis=0)

    y = np.concatenate([
        np.zeros(n, dtype=np.int64),
        np.ones(n, dtype=np.int64),
        np.full(n, 2, dtype=np.int64),
    ])

    X = torch.from_numpy(
        X
    ).float()

    y = torch.from_numpy(
        y
    ).long()

    probe = ThreeClassProbe(
        X.shape[1]
    ).to(device)

    dataset = TensorDataset(
        X,
        y
    )

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
    )

    optimizer = torch.optim.Adam(
        probe.parameters(),
        lr=lr
    )

    criterion = nn.CrossEntropyLoss()

    probe.train()

    for epoch in range(epochs):

        total_loss = 0.0
        correct = 0
        total = 0

        for xb, yb in loader:

            xb = xb.to(device)
            yb = yb.to(device)

            logits = probe(xb)

            loss = criterion(
                logits,
                yb
            )

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += (
                loss.item() * yb.size(0)
            )

            pred = logits.argmax(
                dim=1
            )

            correct += (
                pred == yb
            ).sum().item()

            total += yb.size(0)

        print(
            f"[3-class probe] "
            f"Epoch {epoch + 1}/{epochs} "
            f"Loss={total_loss / total:.4f} "
            f"Acc={correct / total:.4f}"
        )

    return probe


@torch.no_grad()
def predict_three_class(
    probe,
    features,
    device,
):
    probe.eval()

    x = torch.from_numpy(
        np.asarray(features)
    ).float().to(device)

    logits = probe(x)

    probs = F.softmax(
        logits,
        dim=1
    )

    predictions = (
        probs.argmax(dim=1)
        .cpu()
        .numpy()
    )

    return (
        probs.cpu().numpy(),
        predictions
    )


# ============================================================
# OOD metrics
# ============================================================

def evaluate_ood_scores(
    id_scores,
    ood_scores,
):
    """
    Positive class = OOD.
    Higher score means more OOD.
    """

    y_true = np.concatenate([
        np.zeros(
            len(id_scores),
            dtype=np.int64
        ),
        np.ones(
            len(ood_scores),
            dtype=np.int64
        ),
    ])

    y_score = np.concatenate([
        id_scores,
        ood_scores,
    ])

    auroc = roc_auc_score(
        y_true,
        y_score
    )

    aupr = average_precision_score(
        y_true,
        y_score
    )

    # --------------------------------------------------------
    # FPR @ 95% OOD recall
    # --------------------------------------------------------

    fpr, tpr, thresholds = roc_curve(
        y_true,
        y_score
    )

    valid = np.where(
        tpr >= 0.95
    )[0]

    if len(valid) > 0:

        idx = valid[0]

        fpr95 = fpr[idx]
        threshold95 = thresholds[idx]

    else:

        fpr95 = np.nan
        threshold95 = np.nan

    return {
        "AUROC": float(auroc),
        "AUPR_OOD": float(aupr),
        "FPR_at_95_OOD_recall": float(fpr95),
        "threshold_at_95_OOD_recall": float(
            threshold95
        ),
    }


# ============================================================
# Full manuscript evaluation
# ============================================================
def load_checkpoint_for_evaluation(
    cfg,
    checkpoint_path,
):
    """
    Build the experiment architecture/datasets and load an
    already-trained checkpoint.

    NO training is performed.
    """

    device = cfg["device"]

    exp = build_experiment(cfg)

    model = exp["model"]
    print(f"Loading checkpoint for evaluation: {checkpoint_path}")
    load_checkpoint(model, checkpoint_path, device, exp["depth"])

    model.eval()

    print(
        "Checkpoint loaded."
    )

    print(
        "Backbone set to evaluation mode."
    )

    exp["model"] = model

    return exp

def _probe_ood_dataset(cfg, exp):
    """OOD set used to fit the post-hoc probe. Defaults to the training outlier set; set
    cfg['probe_ood'] to cifar10|svhn|both to decouple it from what the backbone saw."""
    want = cfg.get("probe_ood", cfg["outlier_dataset"]).lower()
    if want == cfg["outlier_dataset"].lower():
        return exp["out_train"], want
    tf = get_transforms("cifar100", "test")
    rng = np.random.default_rng(42)
    parts = []
    if want in ("cifar10", "both"):
        parts.append(datasets.CIFAR10("./data", train=True, transform=tf, download=True))
    if want in ("svhn", "both"):
        parts.append(datasets.SVHN("./data", split="train", transform=tf, download=True))
    if not parts:
        raise ValueError(f"probe_ood must be cifar10|svhn|both, got {want}")
    n = min(50000, *[len(p) for p in parts])
    parts = [Subset(p, rng.choice(len(p), size=n, replace=False)) for p in parts]
    return (parts[0] if len(parts) == 1 else torch.utils.data.ConcatDataset(parts)), want


@torch.no_grad()
def label_free_scores(train_z, train_fine, query_z, k=20, device="cpu", chunk=2048):
    """Classifier-free OOD scores of query_z (higher = more OOD); "label_free" is the internal name.
    prototype: 1 - max cosine to the fine-class mean directions (means of train_z per fine label, re-normalised).
    knn:       1 - cosine to the k-th nearest training embedding.
    All inputs are L2-normalised embeddings. Returns (prototype_scores, knn_scores) as numpy arrays."""
    train_z = torch.as_tensor(train_z).float().to(device)
    labels = torch.as_tensor(train_fine).long().to(device)
    query_z = torch.as_tensor(query_z).float()
    protos = torch.stack([train_z[labels == c].mean(0) for c in labels.unique()])
    protos = F.normalize(protos, dim=1)
    proto_s, knn_s = [], []
    for i in range(0, len(query_z), chunk):
        q = query_z[i:i + chunk].to(device)
        proto_s.append((1.0 - (q @ protos.T).max(1).values).cpu())
        knn_s.append((1.0 - (q @ train_z.T).topk(k, dim=1).values[:, -1]).cpu())
    return torch.cat(proto_s).numpy(), torch.cat(knn_s).numpy()


def evaluate_manuscript(
    cfg,
    exp,
):
    """
    Full evaluation of a trained model (the protocol of the paper; CIFAR-100 inliers only).

    Returns a dict with the keys
        representation        kNN / linear / cosine-probe accuracy, fine and coarse
        inlier_classification empty (kept so that older result files keep the same keys)
        ood                   per OOD test set (CIFAR10, SVHN): classifier-free scores (label_free_prototype,
                              label_free_knn) and probe-based scores (generic_ood_score = 1 - P(inlier),
                              specific_outlier_probability_score = P(outlier))
        noise_label_free      classifier-free scores of CIFAR-100 test vs 10 000 noise images
        three_class, noise    three-class probe confusion and noise-detection metrics
    Test sets: CIFAR-100 test (10 000), CIFAR-10 test (10 000), SVHN test (26 032), noise_test. The corruption
    trajectory is not part of this dict; it is run and saved separately (uhcl.report.run_noise_trajectory_evaluation).
    """

    model = exp["model"]
    in_train = exp["in_train"]
    in_test = exp["in_test"]
    out_train = exp["out_train"]
    noise_train = exp["noise_train"]
    noise_test = exp["noise_test"]
    device = cfg["device"]

    batch_size = cfg.get("eval_batch_size", 256)
    probe_epochs = cfg.get("probe_epochs", 100)
    three_class_probe_epochs = cfg.get("three_class_probe_epochs", 100)

    if cfg["inlier_dataset"] != "cifar100":
        raise ValueError(
            "This manuscript evaluation currently assumes CIFAR-100 as the inlier dataset."
        )

    print("\n==================================================")
    print("MANUSCRIPT EVALUATION")
    print("==================================================")
    print("Inlier: CIFAR-100")
    print("Near OOD: CIFAR-10")
    print("Far OOD: SVHN")
    print(f"OOD distribution used to train 3-class probe: {cfg.get('probe_ood', cfg['outlier_dataset'])}")

    # ---------------------------------------------------------
    # Independent held-out OOD test sets
    # ---------------------------------------------------------
    test_transform = get_transforms("cifar100", "test")

    cifar10_test = datasets.CIFAR10(
        "./data", train=False, transform=test_transform, download=True
    )
    svhn_test = datasets.SVHN(
        "./data", split="test", transform=test_transform, download=True
    )

    # ---------------------------------------------------------
    # Frozen feature extraction
    # ---------------------------------------------------------
    print("\n--- Extracting CIFAR-100 train features ---")
    train_z, _, train_fine, train_coarse = extract_eval_features(
        in_train, model, device, batch_size=batch_size, hierarchical=True
    )

    print("\n--- Extracting CIFAR-100 test features ---")
    test_z, _, test_fine, test_coarse = extract_eval_features(
        in_test, model, device, batch_size=batch_size, hierarchical=True
    )

    print("\n--- Extracting OOD TRAIN (probe) features ---")
    probe_ood_set, probe_ood = _probe_ood_dataset(cfg, exp)
    print(f"Probe OOD set: {probe_ood} (backbone outlier set: {cfg['outlier_dataset']})")
    out_train_z, _, _, _ = extract_eval_features(
        probe_ood_set, model, device, batch_size=batch_size, hierarchical=False
    )

    print("\n--- Extracting noise TRAIN features ---")
    noise_train_z, _, _, _ = extract_eval_features(
        noise_train, model, device, batch_size=batch_size, hierarchical=False
    )

    print("\n--- Extracting noise TEST features ---")
    noise_test_z, _, _, _ = extract_eval_features(
        noise_test, model, device, batch_size=batch_size, hierarchical=False
    )

    print("\n--- Extracting CIFAR-10 TEST features ---")
    cifar10_z, _, _, _ = extract_eval_features(
        cifar10_test, model, device, batch_size=batch_size, hierarchical=False
    )

    print("\n--- Extracting SVHN TEST features ---")
    svhn_z, _, _, _ = extract_eval_features(
        svhn_test, model, device, batch_size=batch_size, hierarchical=False
    )

    results = {
        "representation": {},
        "inlier_classification": {},
        "ood": {},
        "three_class": {},
        "noise": {},
    }

    # ---------------------------------------------------------
    # Representation probes
    # ---------------------------------------------------------
    if not cfg.get("skip_representation", False):
        print("\n--- Representation evaluation ---")

        metrics, _ = evaluate_knn(
            train_z, train_fine, test_z, test_fine, k=cfg.get("knn_k", 20)
        )
        results["representation"]["knn_fine"] = metrics
        print("KNN Fine:", metrics)

        metrics, _ = evaluate_knn(
            train_z, train_coarse, test_z, test_coarse, k=cfg.get("knn_k", 20)
        )
        results["representation"]["knn_coarse"] = metrics
        print("KNN Coarse:", metrics)

        linear_fine_probe = fit_representation_probe(
            train_z, train_fine, 100, device, probe_type="linear",
            epochs=probe_epochs, batch_size=batch_size,
            lr=cfg.get("probe_lr", 1e-3),
            weight_decay=cfg.get("probe_weight_decay", 0.0),
        )
        metrics, _ = evaluate_representation_probe(
            linear_fine_probe, test_z, test_fine, device
        )
        results["representation"]["linear_fine"] = metrics
        print("Linear Fine:", metrics)

        linear_coarse_probe = fit_representation_probe(
            train_z, train_coarse, 20, device, probe_type="linear",
            epochs=probe_epochs, batch_size=batch_size,
            lr=cfg.get("probe_lr", 1e-3),
            weight_decay=cfg.get("probe_weight_decay", 0.0),
        )
        metrics, _ = evaluate_representation_probe(
            linear_coarse_probe, test_z, test_coarse, device
        )
        results["representation"]["linear_coarse"] = metrics
        print("Linear Coarse:", metrics)

        angular_fine_probe = fit_representation_probe(
            train_z, train_fine, 100, device, probe_type="angular",
            epochs=probe_epochs, batch_size=batch_size,
            lr=cfg.get("probe_lr", 1e-3),
            weight_decay=cfg.get("probe_weight_decay", 0.0),
        )
        metrics, _ = evaluate_representation_probe(
            angular_fine_probe, test_z, test_fine, device
        )
        results["representation"]["angular_fine"] = metrics
        print("Angular Fine:", metrics)

        angular_coarse_probe = fit_representation_probe(
            train_z, train_coarse, 20, device, probe_type="angular",
            epochs=probe_epochs, batch_size=batch_size,
            lr=cfg.get("probe_lr", 1e-3),
            weight_decay=cfg.get("probe_weight_decay", 0.0),
        )
        metrics, _ = evaluate_representation_probe(
            angular_coarse_probe, test_z, test_coarse, device
        )
        results["representation"]["angular_coarse"] = metrics
        print("Angular Coarse:", metrics)

    # ---------------------------------------------------------
    # Post-hoc 3-class probe
    # ---------------------------------------------------------
    print("\n==================================================")
    print("Training post-hoc Inlier / Outlier / Noise probe")
    print("==================================================")

    three_class_probe = fit_three_class_probe(
        in_features=train_z,
        out_features=out_train_z,
        noise_features=noise_train_z,
        device=device,
        epochs=three_class_probe_epochs,
        batch_size=batch_size,
        lr=cfg.get("three_class_probe_lr", 1e-3),
    )

    print("3-class probe training complete.")

    id_probs, id_pred = predict_three_class(
        three_class_probe, test_z, device
    )
    cifar10_probs, cifar10_pred = predict_three_class(
        three_class_probe, cifar10_z, device
    )
    svhn_probs, svhn_pred = predict_three_class(
        three_class_probe, svhn_z, device
    )
    noise_test_probs, noise_test_pred = predict_three_class(
        three_class_probe, noise_test_z, device
    )

    # ---------------------------------------------------------
    # OOD + 3-class + static noise metrics
    # ---------------------------------------------------------
    ood_datasets = {
        "CIFAR10": {
            "probs": cifar10_probs,
            "pred": cifar10_pred,
            "relation": "near_OOD",
        },
        "SVHN": {
            "probs": svhn_probs,
            "pred": svhn_pred,
            "relation": "far_OOD",
        },
    }

    training_ood = cfg["outlier_dataset"].lower()
    k_lf = cfg.get("knn_k", 20)
    id_proto, id_knn = label_free_scores(train_z, train_fine, test_z, k_lf, device)
    noise_proto, noise_knn = label_free_scores(train_z, train_fine, noise_test_z, k_lf, device)
    results["noise_label_free"] = {
        "prototype": evaluate_ood_scores(id_proto, noise_proto),
        "knn": evaluate_ood_scores(id_knn, noise_knn),
    }
    ood_z = {"CIFAR10": cifar10_z, "SVHN": svhn_z}

    for name, info in ood_datasets.items():
        probs = info["probs"]
        ood_pred = info["pred"]

        seen_during_probe_training = (
            True if probe_ood == "both" else name.lower() == probe_ood
        )
        has_ood_level = any(r in ("ood", "outlier") for r in exp.get("roles", ["ood"]))
        seen_during_backbone_training = has_ood_level and (
            True if training_ood == "both" else name.lower() == training_ood
        )
        ood_proto, ood_knn = label_free_scores(train_z, train_fine, ood_z[name], k_lf, device)

        id_ood_score = 1.0 - id_probs[:, 0]
        ood_ood_score = 1.0 - probs[:, 0]
        generic_ood_metrics = evaluate_ood_scores(
            id_ood_score, ood_ood_score
        )

        specific_outlier_metrics = evaluate_ood_scores(
            id_probs[:, 1], probs[:, 1]
        )

        y_true = np.concatenate([
            np.zeros(len(id_pred), dtype=np.int64),
            np.ones(len(ood_pred), dtype=np.int64),
            np.full(len(noise_test_pred), 2, dtype=np.int64),
        ])
        y_pred = np.concatenate([
            id_pred,
            ood_pred,
            noise_test_pred,
        ])

        three_class_metrics = _classification_metrics(y_true, y_pred)
        cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2])

        static_noise_metrics = evaluate_ood_scores(
            id_probs[:, 2], noise_test_probs[:, 2]
        )

        results["ood"][name] = {
            "relation": info["relation"],
            "seen_during_probe_training": seen_during_probe_training,
            "seen_during_backbone_training": seen_during_backbone_training,
            "label_free_prototype": evaluate_ood_scores(id_proto, ood_proto),
            "label_free_knn": evaluate_ood_scores(id_knn, ood_knn),
            "generic_ood_score": generic_ood_metrics,
            "specific_outlier_probability_score": specific_outlier_metrics,
        }

        results["three_class"][name] = {
            **three_class_metrics,
            "confusion_matrix": cm.tolist(),
        }

        results["noise"][name] = static_noise_metrics

        print(f"\n{name} ({info['relation']})")
        print("Seen during probe training:", seen_during_probe_training)
        print(f"Generic OOD AUROC: {generic_ood_metrics['AUROC']:.4f}")
        print(f"Generic OOD AUPR: {generic_ood_metrics['AUPR_OOD']:.4f}")
        print(
            f"Generic OOD FPR@95: "
            f"{generic_ood_metrics['FPR_at_95_OOD_recall']:.4f}"
        )
        print(
            f"Specific P(outlier) AUROC: "
            f"{specific_outlier_metrics['AUROC']:.4f}"
        )
        print(f"3-class Accuracy: {three_class_metrics['accuracy']:.4f}")
        print(f"3-class Macro F1: {three_class_metrics['f1_macro']:.4f}")
        print(f"Noise AUROC: {static_noise_metrics['AUROC']:.4f}")

    return results

#*******************************************************************
def make_noise_trajectory(
    x0,
    steps=10,
    final_alpha_bar=0.0,
    generator=None,
    noise_kind="uniform",
):
    """
    Corruption trajectory from x0 to noise:

        x_t = sqrt(alpha_bar_t) * x0 + sqrt(1 - alpha_bar_t) * epsilon,
        alpha_bar_t = final_alpha_bar + (1 - final_alpha_bar) * cos^2(pi t / 2),  t = 0, 1/steps, ..., 1.

    epsilon is drawn once per image (noise_kind="uniform": U[0,1), the training noise, used in the paper;
    "gaussian": N(0,1)) and reused at every step, so each image follows one path from clean to pure noise.

    Parameters
    ----------
    x0:
        Tensor [B, C, H, W].

    steps:
        Number of corruption steps.

    final_alpha_bar:
        Signal power at the final step.
        1.0 = no corruption
        0.0 = pure Gaussian noise

    generator:
        Optional torch.Generator for reproducibility.

    Returns
    -------
    trajectory:
        List of tensors:
        [x_0, x_1, ..., x_T]

    alpha_bars:
        Corresponding signal powers.
    """

    if steps < 1:
        raise ValueError(
            "steps must be >= 1"
        )

    if not (
        0.0 <= final_alpha_bar <= 1.0
    ):
        raise ValueError(
            "final_alpha_bar must be in [0, 1]"
        )

    # ---------------------------------------------------------
    # Smooth cosine schedule
    #
    # alpha_bar(0) = 1
    # alpha_bar(T) = final_alpha_bar
    # ---------------------------------------------------------

    t = torch.linspace(
        0.0,
        1.0,
        steps + 1,
        device=x0.device
    )

    cosine_signal = (
        torch.cos(
            0.5 * np.pi * t
        ) ** 2
    )

    alpha_bars = (
        final_alpha_bar
        + (1.0 - final_alpha_bar)
        * cosine_signal
    )

    # ---------------------------------------------------------
    # One fixed noise realization per image
    # ---------------------------------------------------------

    # noise_kind="uniform" matches the training noise (U[0,1)), so the last step is
    # exactly the noise class the probe was fit on; "gaussian" is an unseen-noise check.
    draw = torch.rand if noise_kind == "uniform" else torch.randn
    if noise_kind not in ("uniform", "gaussian"):
        raise ValueError(f"noise_kind must be uniform|gaussian, got {noise_kind}")

    epsilon = draw(
        x0.shape,
        device=x0.device,
        dtype=x0.dtype,
        generator=generator,
    )

    trajectory = []

    for alpha_bar in alpha_bars:

        signal = torch.sqrt(
            alpha_bar
        )

        noise = torch.sqrt(
            1.0 - alpha_bar
        )

        xt = (
            signal * x0
            + noise * epsilon
        )

        trajectory.append(
            xt
        )

    return (
        trajectory,
        alpha_bars.detach().cpu().numpy()
    )
def collect_eval_images(
    dataset,
    device,
    num_samples=2000,
    batch_size=256,
):
    n = min(
        len(dataset),
        num_samples
    )

    subset = torch.utils.data.Subset(
        dataset,
        np.arange(n)
    )

    loader = DataLoader(
        subset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
    )

    images = []
    fine_labels = []
    coarse_labels = []

    for batch in loader:
        images.append(batch[0])
        fine_labels.append(batch[1])

        if len(batch) >= 3:
            coarse_labels.append(batch[2])

    images = torch.cat(
        images,
        dim=0
    )

    fine_labels = torch.cat(
        fine_labels,
        dim=0
    ).numpy()

    if coarse_labels:
        coarse_labels = torch.cat(
            coarse_labels,
            dim=0
        ).numpy()
    else:
        coarse_labels = None

    return (
        images.to(device),
        fine_labels,
        coarse_labels,
    )


@torch.no_grad()
def evaluate_noise_trajectory(
    model,
    inlier_test_set,
    device,
    three_class_probe=None,
    num_samples=2000,
    steps=10,
    batch_size=256,
    final_alpha_bar=0.0,
    seed=42,
    noise_kind="uniform",
):
    """
    Corruption trajectory of `num_samples` CIFAR-100 test images (see make_noise_trajectory; uniform noise by default,
    one fixed noise image per sample, generator seeded with `seed`). Per step: cosine between the embeddings of x_t
    and x_0, and, if a three-class probe is given, its mean P(inlier), P(outlier), P(noise).
    """

    model.eval()

    if three_class_probe is not None:
        three_class_probe.eval()

    x0, fine_labels, coarse_labels = collect_eval_images(
        inlier_test_set,
        device,
        num_samples=num_samples,
        batch_size=batch_size,
    )

    n = x0.size(0)

    generator = torch.Generator(device=device)
    generator.manual_seed(seed)

    trajectory, alpha_bars = make_noise_trajectory(
        x0,
        steps=steps,
        final_alpha_bar=final_alpha_bar,
        generator=generator,
        noise_kind=noise_kind,
    )

    clean_z = []

    for start in range(0, n, batch_size):
        xb = x0[
            start:start + batch_size
        ]

        z, _ = model(xb)

        clean_z.append(
            F.normalize(
                z,
                p=2,
                dim=1
            )
        )

    clean_z = torch.cat(
        clean_z,
        dim=0
    )

    results = {
        "step": [],
        "alpha_bar": [],
        "signal_fraction": [],
        "noise_fraction": [],

        "mean_p_inlier": [],
        "mean_p_outlier": [],
        "mean_p_noise": [],

        "predicted_inlier_fraction": [],
        "predicted_outlier_fraction": [],
        "predicted_noise_fraction": [],

        "mean_clean_cosine_similarity": [],

        "fine_accuracy": [],
        "coarse_accuracy": [],
    }

    for step_idx, xt in enumerate(trajectory):

        all_probs = []
        all_cosine = []

        all_fine_correct = 0
        all_coarse_correct = 0
        all_fine_count = 0
        all_coarse_count = 0

        for start in range(0, n, batch_size):

            xb = xt[
                start:start + batch_size
            ]

            clean_zb = clean_z[
                start:start + batch_size
            ]

            z, _ = model(xb)

            # Embedding geometry.
            z_norm = F.normalize(
                z,
                p=2,
                dim=1
            )

            cosine_sim = (
                z_norm * clean_zb
            ).sum(dim=1)

            all_cosine.append(
                cosine_sim.cpu()
            )

            # Post-hoc 3-class probabilities.
            if three_class_probe is not None:
                clf_logits = three_class_probe(
                    z_norm
                )

                probs = F.softmax(
                    clf_logits,
                    dim=1
                )

                all_probs.append(
                    probs.cpu()
                )

        if all_probs:
            probs = torch.cat(
                all_probs,
                dim=0
            ).numpy()

            pred = probs.argmax(
                axis=1
            )

            mean_p_inlier = float(
                probs[:, 0].mean()
            )
            mean_p_outlier = float(
                probs[:, 1].mean()
            )
            mean_p_noise = float(
                probs[:, 2].mean()
            )

            frac_inlier = float(
                (pred == 0).mean()
            )
            frac_outlier = float(
                (pred == 1).mean()
            )
            frac_noise = float(
                (pred == 2).mean()
            )
        else:
            mean_p_inlier = np.nan
            mean_p_outlier = np.nan
            mean_p_noise = np.nan

            frac_inlier = np.nan
            frac_outlier = np.nan
            frac_noise = np.nan

        cosine_values = torch.cat(
            all_cosine,
            dim=0
        ).numpy()

        mean_cosine = float(
            cosine_values.mean()
        )

        fine_accuracy = (
            float(
                all_fine_correct
                / all_fine_count
            )
            if all_fine_count > 0
            else np.nan
        )

        coarse_accuracy = (
            float(
                all_coarse_correct
                / all_coarse_count
            )
            if all_coarse_count > 0
            else np.nan
        )

        alpha_bar = float(
            alpha_bars[step_idx]
        )

        signal_fraction = float(
            np.sqrt(alpha_bar)
        )

        noise_fraction = float(
            np.sqrt(1.0 - alpha_bar)
        )

        results["step"].append(step_idx)
        results["alpha_bar"].append(alpha_bar)
        results["signal_fraction"].append(
            signal_fraction
        )
        results["noise_fraction"].append(
            noise_fraction
        )

        results["mean_p_inlier"].append(
            mean_p_inlier
        )
        results["mean_p_outlier"].append(
            mean_p_outlier
        )
        results["mean_p_noise"].append(
            mean_p_noise
        )

        results["predicted_inlier_fraction"].append(
            frac_inlier
        )
        results["predicted_outlier_fraction"].append(
            frac_outlier
        )
        results["predicted_noise_fraction"].append(
            frac_noise
        )

        results["mean_clean_cosine_similarity"].append(
            mean_cosine
        )

        results["fine_accuracy"].append(
            fine_accuracy
        )
        results["coarse_accuracy"].append(
            coarse_accuracy
        )

    return results
