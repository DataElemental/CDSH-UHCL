"""ResNet backbone with a two-layer projector; the L2-normalised projector output is the embedding z used by the loss."""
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


class SmallResNet(nn.Module):
    """ResNet-18/50 backbone (optionally ImageNet-pretrained) + projector Linear(512)-ReLU-Linear(embed_dim).
    forward(x) returns (emb, z): emb is z L2-normalised (the embedding used by UHCL), z the raw projector output.
    clf_head (optional, num_classes) is a linear head on emb; the baselines and the auxiliary CE use heads on this embedding."""

    def __init__(self, embed_dim=128, pretrained=False, in_channels=3, depth= 18, num_classes=None):
        super().__init__()
        if depth == 50:
            # Use ResNet50 weights if pretrained is True
            net = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1 if pretrained else None)
            proj_in_features = 2048  # ResNet50 outputs 2048 features before the final layer
        else: # Assuming depth 18 for other cases
            # Use ResNet18 weights if pretrained is True
            net = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
            proj_in_features = 512 # ResNet18 outputs 512 features before the final layer

        if in_channels != 3:
            # If the input channels are not 3, we need to modify the first convolutional layer.
            # We keep the original weights for the 3 input channels and initialize the new channels randomly.
            original_conv1 = net.conv1
            net.conv1 = nn.Conv2d(in_channels, 64, kernel_size=7, stride=2, padding=3, bias=False)
            if pretrained:
                 # Copy weights from the original 3 channels
                 net.conv1.weight.data[:, :3, :, :] = original_conv1.weight.data
                 # Initialize weights for additional channels randomly (e.g., Kaiming initialization)
                 nn.init.kaiming_normal_(net.conv1.weight.data[:, 3:, :, :], mode='fan_out', nonlinearity='relu')


        self.backbone = nn.Sequential(*list(net.children())[:-1])

        # Projector to map backbone features to desired embedding dimension
        self.projector = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)), # Add AdaptiveAvgPool2d to ensure 1x1 spatial dimensions
            nn.Flatten(), # Input: [batch_size, features, 1, 1], Output: [batch_size, features] (features = proj_in_features)
            nn.Linear(proj_in_features, 512), # Input: [batch_size, proj_in_features], Output: [batch_size, 512]
            nn.ReLU(inplace=True),            # Input: [batch_size, 512], Output: [batch_size, 512]
            nn.Linear(512, embed_dim),        # Input: [batch_size, 512], Output: [batch_size, embed_dim]
        )

        # Optional classification head for anomaly/noise detection
        self.clf_head = None
        if num_classes is not None:
            self.clf_head = nn.Linear(embed_dim, num_classes)

    def forward_features_and_logits(self, x):
        """
        Returns:
          emb:  [B, D]
          logits: [B, num_classes]   <- from clf_head (inlier/outlier/noise)
        """
        emb = self(x, return_embeddings=True)
    
        if self.clf_head is None:
            raise ValueError("clf_head is not defined. Make sure num_classes was set.")
    
        logits = self.clf_head(emb)
        return emb, logits

    
    #**** there might be a problem with last layer of my model, 
    #     double check if not including N outputs (classification probablities) in the output cause any error

    
    

    def forward(self, x, return_embeddings=True):
        """Returns (normalised embedding, raw projector output); `return_embeddings` is kept for compatibility and ignored."""
        z = self.backbone(x)
        z = self.projector(z)
        emb = F.normalize(z, p=2, dim=1)

        return emb, z
