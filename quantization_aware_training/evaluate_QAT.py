import os
import sys
import argparse
import torch
import numpy as np
from PIL import Image

# Rewire project root
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)
from models.SPAN import SPAN

from quantize_SPAN_QAT import (prepare_qat_model, count_qat_convs)
from utils.utils_evaluate import evaluate_dataset
from utils.utils_image_processor import (tensor_to_image)

"""
Evaluate a Quantization-Aware Trained (QAT) SPAN model for
single-image super-resolution.

This script reconstructs the QAT model architecture from the original
pretrained FP32 SPAN checkpoint, restores the trained QAT weights and
quantization parameters, and evaluates its super-resolution performance.

@author: Bach
"""

DATASET_DIR = "datasets/DIV2K_LSDIR_valid_HR"
OUTPUT_DIR = "results/span_qat"
MODEL_PATH = "model_zoo/SPAN_QAT.pth"
DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else
    "cpu"
)
SCALE = 4
NUM_IMAGES = 100

# Load model
def load_qat_model(
    original_checkpoint_path,
    qat_checkpoint_path,
    device
):

    # Load original checkpoint to infer architecture.
    original = torch.load(
        original_checkpoint_path,
        map_location="cpu"
    )

    if "params_ema" in original:
        original_state = original["params_ema"]
    elif "params" in original:
        original_state = original["params"]
    elif "state_dict" in original:
        original_state = original["state_dict"]
    else:
        original_state = original

    original_state = {
        key.replace("module.", "", 1)
        if key.startswith("module.") else key: value
        for key, value in original_state.items()
    }

    feature_channels = original_state[
        "conv_1.eval_conv.weight"
    ].shape[0]

    # Recreate original architecture.
    model = SPAN(
        num_in_ch=3,
        num_out_ch=3,
        feature_channels=feature_channels,
        upscale=4
    )

    model.load_state_dict(
        original_state,
        strict=True
    )

    # Recreate QAT wrapper structure.
    model = prepare_qat_model(model)

    # Load trained QAT weights and quantization parameters.
    qat_checkpoint = torch.load(
        qat_checkpoint_path,
        map_location="cpu"
    )

    qat_state = qat_checkpoint.get(
        "model_state_dict",
        qat_checkpoint
    )

    model.load_state_dict(
        qat_state,
        strict=True
    )

    model = model.to(device)
    model.eval()

    print("QAT model loaded.")
    print("QAT convolution layers:", count_qat_convs(model))

    return model

# Main
if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument("--scale", type=int, default=SCALE)
    parser.add_argument("--original_checkpoint", type=str, default="model_zoo/SPAN.pth")
    parser.add_argument("--output", type=str, default=OUTPUT_DIR)
    parser.add_argument("--qat_checkpoint", type=str, default=MODEL_PATH)
    parser.add_argument("--dataset", type=str, default=DATASET_DIR)
    parser.add_argument("--num_images", type=int, default=100)
    args = parser.parse_args()

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    qat_model = load_qat_model(
        args.original_checkpoint,
        args.qat_checkpoint,
        device
    )

    def span_qat_wrapper(lr, scale, device):
        if scale != 4:
            raise ValueError("SPAN only supports x4.")

        # lr is already a PIL Image
        lr_tensor = torch.from_numpy(
            np.array(lr.convert("RGB"))
        ).float() / 255.0

        # HWC -> CHW
        lr_tensor = lr_tensor.permute(2, 0, 1)

        # Add batch dimension
        lr_tensor = lr_tensor.unsqueeze(0).to(device)

        with torch.inference_mode():
            sr = qat_model(lr_tensor)

        sr_image = tensor_to_image(sr)

        return Image.fromarray(sr_image)

    evaluate_dataset(
        dataset_dir=args.dataset,
        output_dir=args.output,
        upscale_fn=span_qat_wrapper,
        model_name="SPAN_QAT",
        scale=args.scale,
        num_images=args.num_images,
        device=device
    )
