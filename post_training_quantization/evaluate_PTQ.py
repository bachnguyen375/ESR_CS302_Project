import torch
import onnxruntime as ort
import numpy as np
from PIL import Image

import os
import sys
import argparse
import numpy as np

# Rewire project root
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)
from utils.utils_evaluate import evaluate_dataset

"""
Evaluates the INT8 PTQ version of SPAN using ONNX Runtime on the DIV2K-LSDIR validation dataset.
The script loads the quantized ONNX model and performs CPU inference. 
Input images are normalized and converted from (Height, Width, Channels) to (Batch, Channels, Height, Width) format before passing onto the model.
The super-resolved outputs are then converted back into PIL images for evaluation.

Evaluating followed the evaluate_dataset() pipeline in utils
@author: Bach
"""

DATASET_DIR = "datasets/DIV2K_LSDIR_valid_HR"
OUTPUT_DIR = "results/span_int8"
MODEL_PATH = "model_zoo/SPAN_int8.onnx"
DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else
    "cpu"
)
SCALE = 4
NUM_IMAGES = 100

"""
SPANINT8
This class acts as a wrapper around the ONNX INT8 model. 
It handles model loading, input preprocessing, inference, and output conversion.
"""
class SPANINT8:
    def __init__(self, model_path):

        self.session = ort.InferenceSession(
            model_path,
            providers=["CPUExecutionProvider"]
        )

        self.input_name = self.session.get_inputs()[0].name

    def upscale(self, lr):
        """
        Upscale via Pre-processing => Model inference => Post-processing
        """
        lr_array = (np.asarray(lr, dtype=np.float32) / 255.0)
        lr_array = np.transpose(lr_array,(2, 0, 1))[None, ...]

        sr = self.session.run(None, {self.input_name: lr_array})[0]
        sr = sr.squeeze(0)
        sr = np.transpose(sr, (1, 2, 0))
        sr = np.clip(sr, 0, 1)
        sr = (sr * 255).round().astype(np.uint8)

        return Image.fromarray(sr)

# Main
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="SPAN INT8 PTQ Evaluation")
    parser.add_argument("--scale", type=int, default=SCALE)
    parser.add_argument("--num_images", type=int, default=NUM_IMAGES)
    parser.add_argument("--dataset", type=str, default=DATASET_DIR)
    parser.add_argument("--output", type=str, default=OUTPUT_DIR)
    parser.add_argument("--checkpoint", type=str, default=MODEL_PATH)

    parser.add_argument(
        "--device",
        type=str,
        default="cpu",
        choices=["cpu"],
        help="ONNX Runtime execution device"
    )

    args = parser.parse_args()

    if args.scale != 4:
        parser.error("SPAN only supports x4 upscaling.")

    device = torch.device("cpu")

    print(f"Using device: {device}")
    print(f"Loading ONNX model: {args.checkpoint}")

    # Load ONNX INT8 model
    int8_model = SPANINT8(args.checkpoint)

    def span_int8_wrapper(lr, scale, device):
        if scale != 4:
            raise ValueError("SPAN only supports x4.")
        return int8_model.upscale(lr)

    # Evaluate
    evaluate_dataset(
        dataset_dir=args.dataset,
        output_dir=args.output,
        upscale_fn=span_int8_wrapper,
        model_name="SPAN_INT8",
        scale=args.scale,
        num_images=args.num_images,
        device=device
    )
