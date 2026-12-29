"""Datasets and transforms.

CIFAR100Hierarchy  CIFAR-100 returning (image, fine label, coarse label), with per-class index lists for tuple sampling
CIFAR10Indexed     CIFAR-10 with per-class index lists (only for CIFAR-10 as the inlier set; not used in the paper)
RandomNoiseDataset noise images drawn fresh on every access, in the network input space (no normalisation)
get_transforms     the training augmentation and the test transform (both end with ImageNet normalisation)

experiment.py imports this module with `import *`, so the imports below are also its imports.
get_random_coarse_split and split_dataset_by_labels are not used by the reported experiments.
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
from .common import ToTensorSafe


IMG_SIZE = {"mnist": 28, "fashionmnist": 28, "emnist": 28, "cifar10": 32, "cifar100": 32, "svhn": 32}

def get_transforms(name, mode="train"):
    """Transform pipeline for dataset `name` (CIFAR images: 32x32).
    mode="train": RandomResizedCrop(32, scale 0.2-1.0), horizontal flip (p 0.5), ColorJitter(0.4, 0.4, 0.4, 0.1),
                  RandomGrayscale (p 0.2), ImageNet mean/std normalisation; applied independently to every image.
    otherwise:    Resize(32) + CenterCrop(32) (identity for 32x32 images) and the same normalisation.
    The grayscale branch (MNIST-type names) is not used for the reported experiments."""
    size = IMG_SIZE.get(name, 32)
    tensorizer = ToTensorSafe()
    if name in ["mnist", "fashionmnist", "emnist"]:
        # grayscale datasets: no ImageNet norm
        if mode == "train":
            return transforms.Compose([tensorizer])
        else:
            return transforms.Compose([transforms.Resize(size), tensorizer])

    # color image datasets (CIFAR*)
    if mode == "train":
        return transforms.Compose([
        transforms.RandomResizedCrop(size, scale=(0.2, 1.0)),
        transforms.RandomHorizontalFlip(p=0.5),
        
        # Color augmentations
        transforms.ColorJitter(
            brightness=0.4,
            contrast=0.4,
            saturation=0.4,
            hue=0.1
        ),
        transforms.RandomGrayscale(p=0.2),
        
        transforms.ToTensor(),
        transforms.Normalize(
            mean=(0.485, 0.456, 0.406),
            std=(0.229, 0.224, 0.225)
        ),
    ])
    
    else:
        # Test-time: no augmentation except resizing + normalization
        return transforms.Compose([
            transforms.Resize(size),
            transforms.CenterCrop(size),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=(0.485, 0.456, 0.406),
                std=(0.229, 0.224, 0.225)
            ),
        ])
class RandomNoiseDataset(Dataset):
      """`num` noise images of `shape` with label -1: uniform U[0,1) per value (the paper) or Gaussian N(0,1). A new image
      is drawn on every access (the index is ignored). The values are used directly as network input, without the
      ImageNet normalisation applied to real images."""
      def __init__(self, num: int, shape: Tuple[int, int, int], kind: str = "uniform"):
            if kind not in ("uniform", "gaussian"):
                raise ValueError(f"noise kind must be uniform|gaussian, got {kind}")
            self.num = num; self.shape = shape; self.kind = kind
      def __len__(self): return self.num
      def __getitem__(self, idx):
            x = torch.rand(self.shape) if self.kind == "uniform" else torch.randn(self.shape)
            return x, -1

import copy
import random
import numpy as np
import torch
from torch.utils.data import Subset

def get_random_coarse_split(dataset, split_ratio=0.5, seed=None):
    """Not used by the reported experiments (kept from an earlier coarse-class split setup).
    Randomly selects a subset of coarse labels to be 'inliers'; returns the set of inlier coarse labels."""
    if seed is not None:
        random.seed(seed)
        np.random.seed(seed)

    all_coarse_labels = list(dataset.coarse_label_indices.keys())
    random.shuffle(all_coarse_labels)
    
    n_inliers = int(len(all_coarse_labels) * split_ratio)
    inlier_labels = set(all_coarse_labels[:n_inliers])
    
    print(f"Split generated: {len(inlier_labels)} Inlier Coarse Classes")
    return inlier_labels

def split_dataset_by_labels(full_dataset, inlier_coarse_labels):
    """Not used by the reported experiments (kept from an earlier coarse-class split setup).
    Splits a dataset into in/out sets based on a pre-defined set of coarse labels."""
    # 1. Identify Outlier Indices for the 'out_dataset'
    #    Iterate through all coarse labels in the dataset; if not in inlier list, it's an outlier.
    outlier_indices = []
    dataset_coarse_keys = full_dataset.coarse_label_indices.keys()
    
    for c_lbl in dataset_coarse_keys:
        if c_lbl not in inlier_coarse_labels:
            outlier_indices.extend(full_dataset.coarse_label_indices[c_lbl])
            
    out_dataset = Subset(full_dataset, outlier_indices)

    # 2. Prepare Inlier Dataset (Deep copy indices to avoid mutation issues)
    in_dataset = copy.copy(full_dataset)
    in_dataset.fine_label_indices = copy.deepcopy(full_dataset.fine_label_indices)
    in_dataset.coarse_label_indices = copy.deepcopy(full_dataset.coarse_label_indices)

    # Filter Coarse Indices: Keep only inlier keys
    in_dataset.coarse_label_indices = {
        c: idxs for c, idxs in in_dataset.coarse_label_indices.items() 
        if c in inlier_coarse_labels
    }

    # Filter Fine Indices: Keep only fine labels belonging to inlier coarse classes
    valid_fine_labels = []
    for fine_lbl, indices in in_dataset.fine_label_indices.items():
        if not indices: continue
        
        # Check coarse label of the first sample in this fine class
        # Access original dataset to get (x, fine, coarse) safely
        _, _, sample_coarse = full_dataset[indices[0]]
        
        if sample_coarse in inlier_coarse_labels:
            valid_fine_labels.append(fine_lbl)
            
    in_dataset.fine_label_indices = {
        f: in_dataset.fine_label_indices[f] for f in valid_fine_labels
    }

    return in_dataset, out_dataset

import torch
from torchvision import datasets
import numpy as np
from collections import defaultdict

class CIFAR100Hierarchy(datasets.CIFAR100):
    """CIFAR-100 returning (image, fine label, coarse label). The coarse label is the official CIFAR-100 superclass
    (20 superclasses of 5 fine classes each; mapping in coarse_to_fine). fine_label_indices / coarse_label_indices map
    each label to the list of dataset indices with that label and are used by the tuple sampler."""
    def __init__(self, root, train=True, transform=None, target_transform=None, download=False):
        super().__init__(root, train=train, transform=transform,
                         target_transform=target_transform, download=download)

        # Define the hierarchy: mapping from fine labels to coarse labels
        # Each key is a coarse label, and the value is a list of fine labels in that category
        self.coarse_to_fine = {
            0: [4, 30, 55, 72, 95],   # aquatic mammals
            1: [1, 32, 67, 73, 91],   # fish
            2: [54, 62, 70, 82, 92],  # flowers
            3: [9, 10, 16, 28, 61],   # food containers
            4: [0, 51, 53, 57, 83],   # fruit and vegetables
            5: [22, 39, 40, 86, 87],  # household electrical devices
            6: [5, 20, 25, 84, 94],   # household furniture
            7: [6, 7, 14, 18, 24],    # insects
            8: [3, 42, 43, 88, 97],   # large carnivores
            9: [12, 17, 37, 68, 76],  # large man-made outdoor things
            10: [23, 33, 49, 60, 71], # large natural outdoor scenes
            11: [15, 19, 21, 31, 38], # large omnivores and herbivores
            12: [34, 63, 64, 66, 75], # medium-sized mammals
            13: [26, 45, 77, 79, 99], # non-insect invertebrates
            14: [2, 11, 35, 46, 98],  # people
            15: [27, 29, 44, 78, 93], # reptiles
            16: [36, 50, 65, 74, 80], # small mammals
            17: [47, 52, 56, 59, 96], # trees
            18: [8, 13, 48, 58, 90],  # vehicles 1
            19: [41, 69, 81, 85, 89], # vehicles 2
        }

        # Create a mapping from fine labels to coarse labels
        self.fine_to_coarse = {}
        for coarse_label, fine_labels in self.coarse_to_fine.items():
            for fine_label in fine_labels:
                self.fine_to_coarse[fine_label] = coarse_label

        # Create coarse_targets array for all samples
        self.coarse_targets = [self.fine_to_coarse[fine_label] for fine_label in self.targets]

        # Create indices for efficient sampling
        self.fine_label_indices = defaultdict(list)
        self.coarse_label_indices = defaultdict(list)

        for i, (fine_label, coarse_label) in enumerate(zip(self.targets, self.coarse_targets)):
            self.fine_label_indices[fine_label].append(i)
            self.coarse_label_indices[coarse_label].append(i)


    def __getitem__(self, index):
        """
        Args:
            index (int): Index
        Returns:
            tuple: (image, fine_target, coarse_target) where fine_target is the index of the target class.
        """
        img, fine_target = super().__getitem__(index)
        coarse_target = self.coarse_targets[index]
        return img, fine_target, coarse_target

class CIFAR10Indexed(datasets.CIFAR10):
    """CIFAR-10 with label_indices (label -> list of dataset indices), for CIFAR-10 as a flat inlier set. In the paper
    CIFAR-10 is only an OOD set and is loaded with torchvision's plain CIFAR10."""
    def __init__(self, root, train=True, transform=None, target_transform=None, download=False):
        super().__init__(root, train=train, transform=transform,
                         target_transform=target_transform, download=download)

        # Create indices for efficient sampling
        self.label_indices = defaultdict(list)
        for i, label in enumerate(self.targets):
            self.label_indices[label].append(i)
