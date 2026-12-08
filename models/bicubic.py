import os
import sys
import argparse
import argparse

from PIL import Image

# Rewire project root
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)
from utils.utils_evaluate import evaluate_dataset


"""
Bicubic implementation using PIL.IMAGE.RESAMPLING.BICUBIC
@author: Bach
"""

# Configuration
DATASET_DIR = "datasets/DIV2K_LSDIR_valid_HR"
OUTPUT_DIR = "results/bicubic"

SCALE = 4
NUM_IMAGES = 100


# Bicubic Upscaling
def bicubic_upscale(image, scale=4, device=None):
    """
    Upscale an image using bicubic interpolation.
    Args:
        image: PIL Image
        scale: Upscaling factor
    Returns:
        PIL Image: Upscaled image
    """

    width, height = image.size
    new_size = (width * scale, height * scale)
    upscaled = image.resize(
        new_size,
        resample=Image.Resampling.BICUBIC
    )

    return upscaled

# Main
if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Bicubic Baseline"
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
        upscale_fn=bicubic_upscale,
        model_name="Bicubic",
        scale=args.scale,
        num_images=args.num_images
    )
