import csv
import gc
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from src.models.mae_vit import ViTClassifier
from src.training.train_classifier_resnet import ResNetClassifier
from src.inference._test_dataset import TestDataset

# --- Configuration ---
DATA_DIR = "./data/labeled/ICPR02/kaggle/evaluation"
VIT_CHECKPOINT = "best_vit_classifier.pth"
RESNET_CHECKPOINT = "best_resnet_classifier.pth"
OUTPUT_FILE = "submission_ensemble.csv"
CLASSES = ["Aphid", "Blast", "RPH", "Rust"]
BATCH_SIZE = 32

# Ensemble weights (ViT performs better individually)
W_VIT = 0.65
W_RESNET = 0.35


def predict_probabilities(model, loader, device):
    """Run inference with TTA (4 geometric transforms), return softmax probabilities per sample."""
    model.eval()
    probs = {}
    with torch.no_grad():
        for images, ids in loader:
            images = images.to(device)
            logits = (
                model(images)
                + model(torch.flip(images, [3]))
                + model(torch.flip(images, [2]))
                + model(torch.rot90(images, 1, [2, 3]))
            ) / 4.0
            batch_probs = F.softmax(logits, dim=1).cpu().numpy()
            for i, sample_id in enumerate(ids):
                probs[sample_id] = batch_probs[i]
    return probs


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    dataset = TestDataset(DATA_DIR)
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False)

    # ViT predictions
    print(f"Loading ViT model ({VIT_CHECKPOINT})...")
    vit_model = ViTClassifier(len(CLASSES)).to(device)
    vit_model.load_state_dict(torch.load(VIT_CHECKPOINT, map_location=device, weights_only=True))
    vit_probs = predict_probabilities(vit_model, loader, device)
    del vit_model
    torch.cuda.empty_cache()
    gc.collect()

    # ResNet predictions
    print(f"Loading ResNet model ({RESNET_CHECKPOINT})...")
    resnet_model = ResNetClassifier(len(CLASSES)).to(device)
    resnet_model.load_state_dict(torch.load(RESNET_CHECKPOINT, map_location=device, weights_only=True))
    resnet_probs = predict_probabilities(resnet_model, loader, device)
    del resnet_model
    torch.cuda.empty_cache()
    gc.collect()

    # Weighted soft voting: combine per-class probabilities from both models
    print("Fusing predictions (soft voting)...")
    results = []
    for sample_id, p_vit in vit_probs.items():
        p_resnet = resnet_probs.get(sample_id)
        if p_resnet is not None:
            fused = p_vit * W_VIT + p_resnet * W_RESNET
        else:
            fused = p_vit
        results.append([sample_id, CLASSES[int(np.argmax(fused))]])

    with open(OUTPUT_FILE, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Id", "Category"])
        writer.writerows(results)
    print(f"Ensemble predictions saved to {OUTPUT_FILE} ({len(results)} samples)")


if __name__ == "__main__":
    main()
