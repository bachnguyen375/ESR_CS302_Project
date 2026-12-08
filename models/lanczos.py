import os
import sys
import argparse
from PIL import Image

# Rewire project root
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)
from utils.utils_evaluate import evaluate_dataset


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
def lanczos_upscale(image, scale=4, device=None):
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
        upscale_fn=lanczos_upscale,
        model_name="Lanczos",
        scale=args.scale,
        num_images=args.num_images
    )
