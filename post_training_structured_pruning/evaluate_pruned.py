import os
import sys
import argparse
import torch

# Add project root to Python import path
PROJECT_ROOT = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)
sys.path.insert(0, PROJECT_ROOT)

from models.SPAN import SPAN
from utils.utils_evaluate import evaluate_dataset


def load_pruned_model(checkpoint_path, device):
    """Load the structurally pruned SPAN model."""

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=False
    )

    # Infer the pruned feature width from the checkpoint
    feature_channels = checkpoint[
        "conv_1.eval_conv.weight"
    ].shape[0]

    model = SPAN(
        num_in_ch=3,
        num_out_ch=3,
        feature_channels=feature_channels,
        upscale=4
    )

    model.load_state_dict(checkpoint, strict=True)

    model = model.to(device)
    model.eval()

    print("Pruned SPAN loaded successfully.")
    print("Feature channels:", feature_channels)

    return model


def pruned_upscale(model, lr, scale, device):
    """Upscale a PIL image using the pruned SPAN model."""

    if scale != 4:
        raise ValueError("SPAN only supports x4 upscaling.")

    import numpy as np
    from PIL import Image

    image = np.asarray(
        lr,
        dtype=np.float32
    ) / 255.0

    tensor = torch.from_numpy(
        image.transpose(2, 0, 1).copy()
    ).unsqueeze(0).to(device)

    with torch.inference_mode():
        output = model(tensor)

    output = (
        output.squeeze(0)
        .clamp(0, 1)
        .cpu()
        .numpy()
        .transpose(1, 2, 0)
    )

    output = (output * 255.0).round().astype(np.uint8)

    return Image.fromarray(output)


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate post-training structured-pruned SPAN"
    )

    parser.add_argument(
        "--checkpoint",
        type=str,
        default="model_zoo/SPAN_pruned_24.pth"
    )

    parser.add_argument(
        "--dataset",
        type=str,
        default="datasets/DIV2K_LSDIR_valid_HR"
    )

    parser.add_argument(
        "--output",
        type=str,
        default="results/span_pruned"
    )

    parser.add_argument(
        "--num_images",
        type=int,
        default=100
    )

    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=["auto", "cpu", "cuda"]
    )

    args = parser.parse_args()

    if args.device == "auto":
        device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
    else:
        device = torch.device(args.device)

    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is not available.")

    print("Using device:", device)
    print("Loading:", args.checkpoint)

    model = load_pruned_model(
        args.checkpoint,
        device
    )

    total_params = sum(
        parameter.numel()
        for parameter in model.parameters()
    )

    print("Total parameters:", total_params)

    def upscale_wrapper(lr, scale, device):
        return pruned_upscale(
            model,
            lr,
            scale,
            device
        )

    evaluate_dataset(
        dataset_dir=args.dataset,
        output_dir=args.output,
        upscale_fn=upscale_wrapper,
        model_name="SPAN_PRUNED",
        scale=4,
        num_images=args.num_images,
        device=device
    )


if __name__ == "__main__":
    main()
