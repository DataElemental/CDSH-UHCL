"""Shared utilities: global seeding and a to-tensor conversion that also accepts tensors."""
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


def set_seed(seed=59):
    """Seed python, numpy and torch (CPU and all CUDA devices). cuDNN is not set to deterministic mode, so GPU runs
    with the same seed agree closely but not bit for bit."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class ToTensorSafe:
    """to_tensor that also accepts a tensor (scaled to [0,1] if it looks like 0-255)."""

    def __call__(self, pic):
        if isinstance(pic, torch.Tensor):
            return pic.float() / 255. if pic.max() > 1 else pic.float()
        return transforms.functional.to_tensor(pic)
