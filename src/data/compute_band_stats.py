import os
import glob
import numpy as np
import rasterio
from tqdm import tqdm

DATA_ROOT = "./data/s2a"
BAND_NAMES = [
    "B1.tif", "B2.tif", "B3.tif", "B4.tif", "B5.tif", "B6.tif",
    "B7.tif", "B8.tif", "B8A.tif", "B9.tif", "B11.tif", "B12.tif",
]


def main():
    """Compute per-band mean and std over the entire S2A dataset using Welford's method."""
    sample_dirs = glob.glob(os.path.join(DATA_ROOT, "**", "B2.tif"), recursive=True)
    sample_dirs = [os.path.dirname(p) for p in sample_dirs]
    print(f"{len(sample_dirs)} samples found. Computing statistics...")

    # Accumulators for online mean/std (float64 to avoid overflow)
    channel_sum = np.zeros(12, dtype=np.float64)
    channel_sq_sum = np.zeros(12, dtype=np.float64)
    channel_count = np.zeros(12, dtype=np.float64)

    for folder in tqdm(sample_dirs):
        try:
            for i, band_name in enumerate(BAND_NAMES):
                path = os.path.join(folder, band_name)
                if not os.path.exists(path):
                    continue
                with rasterio.open(path) as src:
                    img = src.read(1)
                    # Exclude zero-valued border pixels from statistics
                    valid = img[img > 0].astype(np.float64)
                    if valid.size == 0:
                        continue
                    channel_sum[i] += np.sum(valid)
                    channel_sq_sum[i] += np.sum(valid ** 2)
                    channel_count[i] += valid.size
        except Exception:
            pass

    # Derive mean and std: Var(X) = E[X^2] - E[X]^2
    means = channel_sum / channel_count
    stds = np.sqrt(channel_sq_sum / channel_count - means ** 2)

    print("\nBAND_STATS = {")
    print('    "mean": [')
    print(",\n".join(f"        {m:.4f}" for m in means))
    print("    ],")
    print('    "std": [')
    print(",\n".join(f"        {s:.4f}" for s in stds))
    print("    ],")
    print("}")


if __name__ == "__main__":
    main()
