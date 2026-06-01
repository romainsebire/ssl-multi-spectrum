import os
import numpy as np
import rasterio
import matplotlib.pyplot as plt

ROOT_DIR = "./data/s2a"


def find_first_sample(root_dir):
    """Walk the directory tree and return the first folder containing B2 and B4 bands."""
    for dirpath, _, filenames in os.walk(root_dir):
        if "B2.tif" in filenames and "B4.tif" in filenames:
            return dirpath
    return None


def main():
    sample_folder = find_first_sample(ROOT_DIR)
    if sample_folder is None:
        print("Error: no sample folder with B2/B3/B4 bands found.")
        return

    print(f"Sample folder: {sample_folder}")

    with rasterio.open(os.path.join(sample_folder, "B4.tif")) as src:
        red = src.read(1)
    with rasterio.open(os.path.join(sample_folder, "B3.tif")) as src:
        green = src.read(1)
    with rasterio.open(os.path.join(sample_folder, "B2.tif")) as src:
        blue = src.read(1)

    print(f"Image shape: {red.shape} | Max value (red): {red.max()} ({red.dtype})")

    # Sentinel-2 reflectance values are typically 0-10000; clip at 3000 for contrast
    normalize = lambda b: np.clip(b.astype(float) / 3000.0, 0, 1)
    rgb = np.dstack((normalize(red), normalize(green), normalize(blue)))

    output_file = "preview.png"
    plt.imsave(output_file, rgb)
    print(f"RGB preview saved to {output_file}")


if __name__ == "__main__":
    main()
