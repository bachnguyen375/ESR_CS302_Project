import os
import glob
import torch
import time
import os
import numpy as np
from PIL import Image
from tqdm import tqdm

from skimage.metrics import (
    peak_signal_noise_ratio,
    structural_similarity
)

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
    upscale_fn,
    model_name="Model",
    scale=4,
    num_images=100,
    device=None
):
    """
    Evaluate an upscale model on a dataset using PSNR, SSIM, and inference time.

    The function selects the first N images from the dataset, generates
    low-resolution (LR) inputs using bicubic downsampling, and reconstructs
    high-resolution (SR) images using the provided upscaling function.

    It measures reconstruction quality against the original high-resolution
    (HR) images, records inference time, saves the reconstructed images,
    and reports the average evaluation metrics.

    Args:
        dataset_dir (str): Directory containing high-resolution test images.
        output_dir (str): Directory where reconstructed images are saved.
        upscale_fn (callable): Function that performs super-resolution.
        model_name (str): Name of the model being evaluated.
        scale (int): Super-resolution scaling factor (e.g., 4 for x4).
        num_images (int): Maximum number of images to evaluate.
        device (torch.device, optional): Device used for inference (CPU, MPS, or CUDA).

    Returns:
        avg_psnr (float): Average PSNR across evaluated images (dB).
        avg_ssim (float): Average SSIM across evaluated images.
        avg_time (float): Average inference time per image (seconds).
    """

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
        raise RuntimeError(f"No images found in {dataset_dir}")

    print(f"Found {len(image_paths)} images")
    print(f"Model: {model_name}")
    print(f"Upscaling factor: x{scale}")

    psnr_values = []
    ssim_values = []
    inference_times = []

    for image_path in tqdm(image_paths, desc=f"{model_name} Evaluation"):

        filename = os.path.basename(image_path)

        hr = Image.open(image_path).convert("RGB")
        width, height = hr.size

        lr_size = (
            max(1, width // scale),
            max(1, height // scale)
        )

        lr = hr.resize(
            lr_size,
            resample=Image.Resampling.BICUBIC
        )

        # Upscale using the provided function
        if device is not None and device.type == "cuda":
            torch.cuda.synchronize(device)

        start_time = time.perf_counter()

        # Upscale using the provided function
        sr = upscale_fn(lr, scale, device)

        # Synchronize CUDA after inference
        if device is not None and device.type == "cuda":
            torch.cuda.synchronize(device)

        inference_time = time.perf_counter() - start_time
        inference_times.append(inference_time)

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
    logging(model_name, scale, avg_psnr, avg_ssim, avg_time, inference_times, len(image_paths))

    return avg_psnr, avg_ssim, avg_time

def logging(model_name, scale, avg_psnr, avg_ssim, avg_time, inference_times, num_image):
    """
    Log data for comparison, used in evaluate_dataset()
    """
    print(f"\n========== {model_name} Results ==========")
    print(f"Images evaluated: {num_image}")
    print(f"Scale factor: x{scale}")
    print(f"Average PSNR: {avg_psnr:.4f} dB")
    print(f"Average SSIM: {avg_ssim:.4f}")
    print(f"Average inference time: {avg_time:.6f} seconds")
    print(f"Total inference time: {sum(inference_times):.4f} seconds")
    print("=====================================")