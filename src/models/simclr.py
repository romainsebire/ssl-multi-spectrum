import random
import torch
import torch.nn as nn
from torchvision import models, transforms


class SimCLRAugmentation:
    """Spatial augmentations for multi-spectral contrastive learning."""

    def __init__(self, size=64):
        self.crop = transforms.RandomResizedCrop(size, scale=(0.4, 1.0))

    def __call__(self, x):
        # Random crop (most important augmentation for SimCLR)
        x = self.crop(x)
        # Horizontal flip
        if random.random() > 0.5:
            x = torch.flip(x, [2])
        # 90-degree rotation
        if random.random() > 0.5:
            x = torch.rot90(x, 1, [1, 2])
        # Gaussian noise (simulates spectral jitter for satellite imagery)
        if random.random() > 0.5:
            noise = torch.randn_like(x) * 0.05
            x = torch.clamp(x + noise, 0, 1)
        return x


class SimCLR(nn.Module):
    """SimCLR with ResNet-18 backbone adapted for 12-channel input."""

    def __init__(self, in_channels=12, projection_dim=128):
        super().__init__()
        self.backbone = models.resnet18(weights=None)
        # Replace first conv to accept 12 spectral bands instead of 3 RGB channels
        self.backbone.conv1 = nn.Conv2d(in_channels, 64, kernel_size=7, stride=2, padding=3, bias=False)
        feat_dim = self.backbone.fc.in_features
        # Remove classification head; backbone outputs feature vectors
        self.backbone.fc = nn.Identity()
        # Projection head maps features to a lower-dim space for contrastive loss
        self.projection_head = nn.Sequential(
            nn.Linear(feat_dim, 512),
            nn.ReLU(),
            nn.Linear(512, projection_dim),
        )

    def forward(self, x):
        features = self.backbone(x)
        projections = self.projection_head(features)
        return features, projections


def nt_xent_loss(z1, z2, temperature=0.5):
    """Normalized temperature-scaled cross-entropy loss (NT-Xent).

    Brings positive pairs (two augmented views of the same image) closer
    and pushes all other pairs apart in the projection space.
    """
    batch_size = z1.shape[0]
    z = torch.cat([z1, z2], dim=0)
    z = nn.functional.normalize(z, dim=1)
    # Cosine similarity matrix scaled by temperature
    sim = torch.mm(z, z.t()) / temperature
    # Positive pairs: sample i pairs with i+batch_size
    labels = torch.cat([torch.arange(batch_size) + batch_size, torch.arange(batch_size)], dim=0).to(z1.device)
    # Mask self-similarity (diagonal)
    mask = torch.eye(2 * batch_size, dtype=torch.bool).to(z1.device)
    sim.masked_fill_(mask, -9e15)
    return nn.CrossEntropyLoss()(sim, labels)
