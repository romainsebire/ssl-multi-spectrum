import csv
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.training.train_classifier_resnet import ResNetClassifier
from src.inference._test_dataset import TestDataset

MODEL_PATH = "best_resnet_classifier.pth"
TEST_DIR = "./data/labeled/ICPR02/kaggle/evaluation"
OUTPUT_FILE = "submission_resnet.csv"
CLASSES = ["Aphid", "Blast", "RPH", "Rust"]


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    dataset = TestDataset(TEST_DIR)
    loader = DataLoader(dataset, batch_size=32, shuffle=False)

    model = ResNetClassifier(len(CLASSES)).to(device)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device, weights_only=True))
    model.eval()

    results = []
    with torch.no_grad():
        for images, ids in loader:
            images = images.to(device)
            _, preds = torch.max(model(images), 1)
            for i, idx in enumerate(preds):
                results.append([ids[i], CLASSES[idx.item()]])

    with open(OUTPUT_FILE, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Id", "Category"])
        writer.writerows(results)
    print(f"Predictions saved to {OUTPUT_FILE} ({len(results)} samples)")


if __name__ == "__main__":
    main()
