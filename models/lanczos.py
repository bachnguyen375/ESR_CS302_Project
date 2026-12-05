
import os
import glob
import argparse
import time

import numpy as np
from PIL import Image
from tqdm import tqdm
from skimage.metrics import (
    peak_signal_noise_ratio,
    structural_similarity
)


"""
Lanczos implementation using PIL.Image.Resampling.LANCZOS

HR -> LR: Bicubic downsampling (same degradation as Bicubic baseline)
LR -> SR: Lanczos interpolation

@author: Ngoc Tran
"""

# Configuration
DATASET_DIR = "datasets/DIV2K_LSDIR_valid_HR"
OUTPUT_DIR = "results/lanczos"

SCALE = 4
NUM_IMAGES = 100


# Lanczos Upscaling
def lanczos_upscale(image, scale=4):
    """
    Upscale an image using Lanczos interpolation.

    Args:
        image: PIL Image (LR)
        scale: Upscaling factor

    Returns:
        PIL Image: Upscaled image
    """

    width, height = image.size

    new_size = (
        width * scale,
        height * scale
    )

    upscaled = image.resize(
        new_size,
        resample=Image.Resampling.LANCZOS
    )

    return upscaled


# Image Evaluation
def calculate_metrics(hr, sr):
    """
    Calculate PSNR and SSIM between HR and SR images.
    """

    hr_array = np.array(hr).astype(np.float32)
    sr_array = np.array(sr).astype(np.float32)

    psnr = peak_signal_noise_ratio(
        hr_array,
        sr_array,
        data_range=255
    )

    ssim = structural_similarity(
        hr_array,
        sr_array,
        channel_axis=2,
        data_range=255
    )

    return psnr, ssim


# Dataset Evaluation
def evaluate_dataset(
    dataset_dir,
    output_dir,
    scale=4,
    num_images=100
):

    if scale <= 0:
        raise ValueError("Scale must be positive.")

    os.makedirs(output_dir, exist_ok=True)

    # Find image files
    image_paths = sorted(
        glob.glob(os.path.join(dataset_dir, "*"))
    )

    image_paths = [
        path for path in image_paths
        if path.lower().endswith(
            (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")
        )
    ]

    # Select first N images
    image_paths = image_paths[:num_images]

    if len(image_paths) == 0:
        raise RuntimeError(
            f"No images found in {dataset_dir}"
        )

    print(f"Found {len(image_paths)} images")
    print(f"Upscaling factor: x{scale}")

    psnr_values = []
    ssim_values = []
    inference_times = []

    for image_path in tqdm(
        image_paths,
        desc="Lanczos Evaluation"
    ):

        filename = os.path.basename(image_path)

        with Image.open(image_path) as image:
            hr = image.convert("RGB")

        width, height = hr.size

        # Generate LR using the SAME degradation
        # protocol as the Bicubic baseline.
        lr_size = (
            max(1, width // scale),
            max(1, height // scale)
        )

        lr = hr.resize(
            lr_size,
            resample=Image.Resampling.BICUBIC
        )

        # Lanczos upscaling
        start_time = time.perf_counter()

        sr = lanczos_upscale(lr, scale)

        inference_time = time.perf_counter() - start_time

        inference_times.append(inference_time)

        # Match original HR dimensions
        sr = sr.crop((0, 0, width, height))

        # Evaluate
        psnr, ssim = calculate_metrics(hr, sr)

        psnr_values.append(psnr)
        ssim_values.append(ssim)

        # Save reconstructed image
        save_path = os.path.join(output_dir, filename)
        sr.save(save_path)

    # Average metrics
    avg_psnr = np.mean(psnr_values)
    avg_ssim = np.mean(ssim_values)
    avg_time = np.mean(inference_times)

    print("\n========== Lanczos Results ==========")
    print(f"Images evaluated: {len(image_paths)}")
    print(f"Scale factor: x{scale}")
    print(f"Average PSNR: {avg_psnr:.4f} dB")
    print(f"Average SSIM: {avg_ssim:.4f}")
    print(f"Average inference time: {avg_time:.6f} seconds")
    print(f"Total inference time: {sum(inference_times):.4f} seconds")
    print("=====================================")

    return avg_psnr, avg_ssim, avg_time


# Main
if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Lanczos Super-Resolution Baseline"
    )

    parser.add_argument(
        "--scale",
        type=int,
        default=SCALE,
        help="Upscaling factor (default: 4)"
    )

    parser.add_argument(
        "--num_images",
        type=int,
        default=NUM_IMAGES,
        help="Number of images to evaluate (default: 100)"
    )

    parser.add_argument(
        "--dataset",
        type=str,
        default=DATASET_DIR,
        help="Path to HR dataset"
    )

    parser.add_argument(
        "--output",
        type=str,
        default=OUTPUT_DIR,
        help="Output directory"
    )

    args = parser.parse_args()

    evaluate_dataset(
        dataset_dir=args.dataset,
        output_dir=args.output,
        scale=args.scale,
        num_images=args.num_images
    )
