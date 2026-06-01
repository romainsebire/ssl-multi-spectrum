import os
import glob
import numpy as np
import rasterio
import torch
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader

from src.models.mae_vit import MAE_ViT

# --- Configuration ---
DATA_PATH = "./data/s2a"
BATCH_SIZE = 64
EPOCHS = 10
LR = 1.5e-4
IMG_SIZE = 64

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

BAND_FILES = [
    "B1.tif", "B2.tif", "B3.tif", "B4.tif", "B5.tif", "B6.tif",
    "B7.tif", "B8.tif", "B8A.tif", "B9.tif", "B11.tif", "B12.tif",
]


class SentinelMAEDataset(Dataset):
    """Unlabeled Sentinel-2 dataset for MAE pretraining."""

    def __init__(self, root_dir):
        print("Indexing images...")
        self.samples = [
            os.path.dirname(p)
            for p in glob.glob(os.path.join(root_dir, "**", "B2.tif"), recursive=True)
        ]
        print(f"Dataset loaded: {len(self.samples)} images.")
        self.mean = torch.from_numpy(BAND_STATS["mean"]).view(12, 1, 1)
        self.std = torch.from_numpy(BAND_STATS["std"]).view(12, 1, 1)

    def __len__(self):
        return len(self.samples)

    def _load_bands(self, folder):
        """Load 12 bands, center-crop to 64x64, and apply Z-score normalization."""
        layers = []
        try:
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
            # Z-score normalization using precomputed dataset statistics
            stack = (stack - self.mean) / self.std
            # Clip outliers beyond 5 standard deviations
            return torch.clamp(stack, -5.0, 5.0)
        except Exception:
            return torch.zeros(12, IMG_SIZE, IMG_SIZE)

    def __getitem__(self, idx):
        return self._load_bands(self.samples[idx])


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    dataset = SentinelMAEDataset(DATA_PATH)
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=4, pin_memory=True)

    model = MAE_ViT().to(device)
    optimizer = optim.AdamW(model.parameters(), lr=LR, betas=(0.9, 0.95), weight_decay=0.05)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

    for epoch in range(EPOCHS):
        model.train()
        total_loss, steps = 0.0, 0
        for imgs in loader:
            imgs = imgs.to(device)
            optimizer.zero_grad()
            loss = model(imgs)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            steps += 1
            if steps % 100 == 0:
                print(f"Epoch {epoch + 1} [{steps}/{len(loader)}] Loss: {loss.item():.4f}")

        avg_loss = total_loss / steps
        scheduler.step()
        print(f"=== Epoch {epoch + 1}/{EPOCHS} done. Avg loss: {avg_loss:.4f} ===")
        torch.save(model.state_dict(), f"mae_vit_epoch_{epoch + 1}.pth")


if __name__ == "__main__":
    main()
