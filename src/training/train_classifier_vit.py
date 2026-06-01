import os
import numpy as np
import rasterio
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, random_split

from src.models.mae_vit import ViTClassifier

# --- Configuration ---
DATA_PATH = "./data/labeled/ICPR02/kaggle"
MAE_CHECKPOINT = "mae_vit_epoch_10.pth"
BATCH_SIZE = 32
EPOCHS = 30
LR = 1e-4
NUM_CLASSES = 4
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

CLASSES = ["Aphid", "Blast", "RPH", "Rust"]


class LabeledViTDataset(Dataset):
    """Labeled dataset with Z-score normalization for ViT classifier."""

    def __init__(self, root_dir):
        self.class_to_idx = {name: i for i, name in enumerate(CLASSES)}
        self.samples, self.targets = [], []
        for cls in CLASSES:
            cls_dir = os.path.join(root_dir, cls)
            if not os.path.isdir(cls_dir):
                continue
            for d in os.listdir(cls_dir):
                if os.path.isdir(os.path.join(cls_dir, d)):
                    self.samples.append(os.path.join(cls_dir, d))
                    self.targets.append(self.class_to_idx[cls])
        self.mean = torch.from_numpy(BAND_STATS["mean"]).view(12, 1, 1)
        self.std = torch.from_numpy(BAND_STATS["std"]).view(12, 1, 1)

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
        return self._load_bands(self.samples[idx]), self.targets[idx]


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    full_dataset = LabeledViTDataset(DATA_PATH)
    train_size = int(0.8 * len(full_dataset))
    val_size = len(full_dataset) - train_size
    train_set, val_set = random_split(full_dataset, [train_size, val_size])

    train_loader = DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=BATCH_SIZE, shuffle=False)

    model = ViTClassifier(NUM_CLASSES).to(device)

    try:
        model.load_mae_weights(MAE_CHECKPOINT)
    except Exception as e:
        print(f"Error loading MAE weights: {e}")
        return

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=LR, weight_decay=0.05)
    best_val_acc = 0.0

    for epoch in range(EPOCHS):
        model.train()
        running_loss, correct, total = 0.0, 0, 0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
            _, preds = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (preds == labels).sum().item()
        train_acc = 100.0 * correct / total

        model.eval()
        val_correct, val_total = 0, 0
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                _, preds = torch.max(model(images), 1)
                val_total += labels.size(0)
                val_correct += (preds == labels).sum().item()
        val_acc = 100.0 * val_correct / val_total

        print(f"Epoch [{epoch + 1}/{EPOCHS}] Loss: {running_loss / len(train_loader):.4f} | "
              f"Train: {train_acc:.2f}% | Val: {val_acc:.2f}%")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), "best_vit_classifier.pth")
            print(f"  -> New best model saved (Val: {best_val_acc:.2f}%)")


if __name__ == "__main__":
    main()
