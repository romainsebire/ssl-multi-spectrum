import os
import glob
import random
import numpy as np
import rasterio
import torch
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader

from src.models.simclr import SimCLR, SimCLRAugmentation, nt_xent_loss

# --- Configuration ---
BATCH_SIZE = 64
LEARNING_RATE = 1e-3
EPOCHS = 5
IMAGE_SIZE = 64
DATA_PATH = "./data/s2a"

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


class SentinelSSLDataset(Dataset):
    """Unlabeled Sentinel-2 dataset for SimCLR pretraining."""

    def __init__(self, root_dir, transform=None):
        self.transform = transform
        print("Indexing images...")
        self.samples = [
            os.path.dirname(p)
            for p in glob.glob(os.path.join(root_dir, "**", "B2.tif"), recursive=True)
        ]
        print(f"Dataset loaded: {len(self.samples)} images found.")

    def __len__(self):
        return len(self.samples)

    def _load_bands(self, folder):
        """Load 12 bands, Z-score normalize, center-crop to 128x128 for augmentation."""
        layers = []
        try:
            for i, band_file in enumerate(BAND_FILES):
                with rasterio.open(os.path.join(folder, band_file)) as src:
                    arr = src.read(1).astype(np.float32)
                    arr = (arr - BAND_STATS["mean"][i]) / BAND_STATS["std"][i]
                    h, w = arr.shape
                    cy, cx = h // 2, w // 2
                    y1, x1 = max(0, cy - 64), max(0, cx - 64)
                    crop = arr[y1 : y1 + 128, x1 : x1 + 128]
                    if crop.shape[0] < 128 or crop.shape[1] < 128:
                        padded = np.zeros((128, 128), dtype=np.float32)
                        padded[: crop.shape[0], : crop.shape[1]] = crop
                        crop = padded
                    layers.append(crop)
            stack = np.stack(layers)
            # Skip near-empty images (e.g. mostly black borders)
            if np.mean(stack) < 0.01:
                return None
            return stack
        except Exception:
            return None

    def __getitem__(self, idx):
        """Return two independently augmented views of the same image."""
        img = self._load_bands(self.samples[idx])
        # Skip corrupted/empty samples by advancing to the next valid one
        while img is None:
            idx = (idx + 1) % len(self.samples)
            img = self._load_bands(self.samples[idx])
        tensor = torch.from_numpy(img)
        if self.transform:
            return self.transform(tensor), self.transform(tensor)
        return tensor, tensor


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    dataset = SentinelSSLDataset(DATA_PATH, transform=SimCLRAugmentation(size=IMAGE_SIZE))
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=4, pin_memory=True)

    model = SimCLR().to(device)
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0.0
        for step, (v1, v2) in enumerate(loader):
            v1, v2 = v1.to(device), v2.to(device)
            optimizer.zero_grad()
            _, z1 = model(v1)
            _, z2 = model(v2)
            loss = nt_xent_loss(z1, z2)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            if step % 10 == 0:
                print(f"Epoch [{epoch + 1}/{EPOCHS}] Step [{step}/{len(loader)}] Loss: {loss.item():.4f}")

        avg_loss = total_loss / len(loader)
        print(f"=== Epoch {epoch + 1} done. Avg loss: {avg_loss:.4f} ===")
        torch.save(model.state_dict(), f"ssl_simclr_epoch_{epoch + 1}.pth")


if __name__ == "__main__":
    main()
