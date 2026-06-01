import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from torchvision import models

from src.data.labeled_dataset import LabeledSentinelDataset

# --- Configuration ---
BATCH_SIZE = 32
LEARNING_RATE = 1e-4
EPOCHS = 26
NUM_CLASSES = 4
DATA_PATH = "./data/labeled/ICPR02/kaggle"
SSL_CHECKPOINT = "ssl_simclr_epoch_5.pth"


class ResNetClassifier(nn.Module):
    """ResNet-18 classifier with 12-channel input, initialized from SimCLR backbone."""

    def __init__(self, num_classes=4):
        super().__init__()
        self.backbone = models.resnet18(weights=None)
        # Adapt first conv layer for 12-channel multi-spectral input
        self.backbone.conv1 = nn.Conv2d(12, 64, kernel_size=7, stride=2, padding=3, bias=False)
        # Remove original classification head; use as feature extractor
        self.backbone.fc = nn.Identity()
        self.classifier = nn.Linear(512, num_classes)

    def forward(self, x):
        return self.classifier(self.backbone(x))


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    full_dataset = LabeledSentinelDataset(DATA_PATH)
    train_size = int(0.8 * len(full_dataset))
    val_size = len(full_dataset) - train_size
    train_set, val_set = random_split(full_dataset, [train_size, val_size])

    train_loader = DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=BATCH_SIZE, shuffle=False)
    print(f"Data: {len(train_set)} train, {len(val_set)} val")

    model = ResNetClassifier(NUM_CLASSES).to(device)

    # Load SimCLR backbone weights (skip projection head)
    try:
        checkpoint = torch.load(SSL_CHECKPOINT, map_location=device, weights_only=True)
        state_dict = {}
        for k, v in checkpoint.items():
            if k.startswith("backbone."):
                state_dict[k.replace("backbone.", "")] = v
        model.backbone.load_state_dict(state_dict, strict=False)
        print("SimCLR weights loaded.")
    except Exception as e:
        print(f"Warning: could not load SSL weights ({e}). Training from scratch.")

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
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
                outputs = model(images)
                _, preds = torch.max(outputs, 1)
                val_total += labels.size(0)
                val_correct += (preds == labels).sum().item()
        val_acc = 100.0 * val_correct / val_total

        print(f"Epoch [{epoch + 1}/{EPOCHS}] Loss: {running_loss / len(train_loader):.4f} | "
              f"Train: {train_acc:.2f}% | Val: {val_acc:.2f}%")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), "best_resnet_classifier.pth")
            print(f"  -> New best model saved (Val: {best_val_acc:.2f}%)")


if __name__ == "__main__":
    main()
