import os
import numpy as np
import rasterio
import torch
from torch.utils.data import Dataset

# Per-band statistics computed on the S2A agricultural dataset (see compute_band_stats.py)
BAND_STATS = {
    "mean": [
        1295.0009, 1451.5737, 1714.8955, 1955.1634, 2295.8645, 2822.0442,
        3054.8946, 3181.4385, 3217.6201, 3328.2031, 2697.5978, 2123.0536,
    ],
    "std": [
        2161.9718, 2155.9483, 2041.8003, 2098.9490, 2068.6671, 1882.6053,
        1830.5629, 1878.3066, 1745.6712, 1985.4691, 1225.5768, 1120.5761,
    ],
}

BAND_FILES = [
    "B1.tif", "B2.tif", "B3.tif", "B4.tif", "B5.tif", "B6.tif",
    "B7.tif", "B8.tif", "B8A.tif", "B9.tif", "B11.tif", "B12.tif",
]

CLASSES = ["Aphid", "Blast", "RPH", "Rust"]
IMG_SIZE = 64


class LabeledSentinelDataset(Dataset):
    """Labeled Sentinel-2 dataset for supervised training (12-band, Z-score)."""

    def __init__(self, root_dir, transform=None):
        self.root_dir = root_dir
        self.transform = transform
        self.class_to_idx = {name: i for i, name in enumerate(CLASSES)}
        self.samples = []
        self.targets = []

        for cls_name in CLASSES:
            class_dir = os.path.join(root_dir, cls_name)
            if not os.path.isdir(class_dir):
                continue
            for entry in os.listdir(class_dir):
                full_path = os.path.join(class_dir, entry)
                if os.path.isdir(full_path) and os.path.exists(os.path.join(full_path, "B2.tif")):
                    self.samples.append(full_path)
                    self.targets.append(self.class_to_idx[cls_name])

        print(f"Labeled dataset: {len(self.samples)} samples across {len(CLASSES)} classes.")

    def __len__(self):
        return len(self.samples)

    def _load_bands(self, folder_path):
        """Load all 12 bands, center-crop to IMG_SIZE, and apply Z-score normalization."""
        layers = []
        for i, band_file in enumerate(BAND_FILES):
            path = os.path.join(folder_path, band_file)
            if not os.path.exists(path):
                layers.append(np.zeros((IMG_SIZE, IMG_SIZE), dtype=np.float32))
                continue
            with rasterio.open(path) as src:
                arr = src.read(1).astype(np.float32)
                mu = BAND_STATS["mean"][i]
                sigma = BAND_STATS["std"][i]
                # Z-score normalization: (pixel - mean) / std
                arr = (arr - mu) / sigma
                h, w = arr.shape
                if h < IMG_SIZE or w < IMG_SIZE:
                    # Pad small images with zeros
                    padded = np.zeros((IMG_SIZE, IMG_SIZE), dtype=np.float32)
                    padded[: min(h, IMG_SIZE), : min(w, IMG_SIZE)] = arr[: min(h, IMG_SIZE), : min(w, IMG_SIZE)]
                    layers.append(padded)
                else:
                    cy, cx = h // 2, w // 2
                    half = IMG_SIZE // 2
                    layers.append(arr[cy - half : cy + half, cx - half : cx + half])
        return np.stack(layers)

    def __getitem__(self, idx):
        img = torch.from_numpy(self._load_bands(self.samples[idx]))
        if self.transform:
            img = self.transform(img)
        return img, self.targets[idx]
