import os
import numpy as np
import rasterio
import torch
from torch.utils.data import Dataset

# Per-band statistics computed on the S2A agricultural dataset
BAND_FILES = [
    "B1.tif", "B2.tif", "B3.tif", "B4.tif", "B5.tif", "B6.tif",
    "B7.tif", "B8.tif", "B8A.tif", "B9.tif", "B11.tif", "B12.tif",
]

BAND_STATS = {
    "mean": np.array([
        1295.0009, 1451.5737, 1714.8955, 1955.1634, 2295.8645, 2822.0442,
        3054.8946, 3181.4385, 3217.6201, 3328.2031, 2697.5978, 2123.0536,
    ], dtype=np.float32),
    "std": np.array([
        2161.9718, 2155.9483, 2041.8003, 2098.9490, 2068.6671, 1882.6053,
        1830.5629, 1878.3066, 1745.6712, 1985.4691, 1225.5768, 1120.5761,
    ], dtype=np.float32),
}

IMG_SIZE = 64


class TestDataset(Dataset):
    """Test dataset for inference (Z-score normalization, 12 bands)."""

    def __init__(self, root_dir):
        self.root_dir = root_dir
        self.samples = [d for d in os.listdir(root_dir) if os.path.isdir(os.path.join(root_dir, d))]
        self.mean = torch.from_numpy(BAND_STATS["mean"]).view(12, 1, 1)
        self.std = torch.from_numpy(BAND_STATS["std"]).view(12, 1, 1)
        print(f"Test dataset: {len(self.samples)} samples.")

    def __len__(self):
        return len(self.samples)

    def _load_bands(self, folder):
        """Load 12 bands, center-crop to 64x64, and apply Z-score normalization."""
        layers = []
        for band_file in BAND_FILES:
            path = os.path.join(folder, band_file)
            if not os.path.exists(path):
                layers.append(np.zeros((IMG_SIZE, IMG_SIZE), dtype=np.float32))
                continue
            with rasterio.open(path) as src:
                arr = src.read(1).astype(np.float32)
                h, w = arr.shape
                if h < IMG_SIZE or w < IMG_SIZE:
                    padded = np.zeros((IMG_SIZE, IMG_SIZE), dtype=np.float32)
                    padded[: min(h, IMG_SIZE), : min(w, IMG_SIZE)] = arr[: min(h, IMG_SIZE), : min(w, IMG_SIZE)]
                    layers.append(padded)
                else:
                    cy, cx = h // 2, w // 2
                    half = IMG_SIZE // 2
                    layers.append(arr[cy - half : cy + half, cx - half : cx + half])
        stack = torch.from_numpy(np.stack(layers))
        return (stack - self.mean) / self.std

    def __getitem__(self, idx):
        sample_id = self.samples[idx]
        return self._load_bands(os.path.join(self.root_dir, sample_id)), sample_id
