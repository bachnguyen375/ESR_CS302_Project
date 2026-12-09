import os
import sys
import glob
import time
import argparse

import numpy as np
from PIL import Image

import torch

from skimage.metrics import (
    peak_signal_noise_ratio,
    structural_similarity
)

# Rewire project root
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)
from models.SPAN import SPAN

from quantize_SPAN_QAT import (
    prepare_qat_model,
    count_qat_convs
)

# --------------------------------------------------
# Load model
# --------------------------------------------------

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


# --------------------------------------------------
# Image utilities
# --------------------------------------------------

def load_rgb(path):

    image = Image.open(path).convert("RGB")

    image = np.asarray(
        image,
        dtype=np.float32
    ) / 255.0

    tensor = torch.from_numpy(
        image.transpose(2, 0, 1).copy()
    ).unsqueeze(0)

    return tensor


def tensor_to_image(tensor):

    image = tensor.squeeze(0).detach().cpu()

    image = image.clamp(0, 1).numpy()

    image = image.transpose(1, 2, 0)

    return np.round(
        image * 255.0
    ).astype(np.uint8)


# --------------------------------------------------
# Evaluation
# --------------------------------------------------

def evaluate_dataset(
    model,
    output_dir,
    lr_dir,
    hr_dir,
    device,
    max_images=100
):
    os.makedirs(output_dir, exist_ok=True)

    lr_paths = sorted(
        glob.glob(os.path.join(lr_dir, "*.png"))
    )

    hr_paths = sorted(
        glob.glob(os.path.join(hr_dir, "*.png"))
    )

    if not lr_paths or not hr_paths:
        raise RuntimeError(
            "No PNG images found. Check your LR and HR directories."
        )

    # Match images by filename.
    hr_lookup = {
        os.path.splitext(os.path.basename(path))[0]: path
        for path in hr_paths
    }

    pairs = []

    for lr_path in lr_paths:

        lr_name = os.path.splitext(
            os.path.basename(lr_path)
        )[0]

        # Remove x4 suffix.
        hr_name = lr_name.replace("x4", "")

        if hr_name in hr_lookup:
            pairs.append(
                (lr_path, hr_lookup[hr_name])
            )

    pairs = pairs[:max_images]

    if not pairs:
        raise RuntimeError(
            "No matching LR/HR filenames were found."
        )

    psnr_values = []
    ssim_values = []
    inference_times = []

    print(f"Evaluating {len(pairs)} images...")

    with torch.inference_mode():

        for index, (lr_path, hr_path) in enumerate(pairs):

            lr = load_rgb(lr_path).to(device)

            hr = np.asarray(
                Image.open(hr_path).convert("RGB"),
                dtype=np.uint8
            )

            if device.type == "cuda":
                torch.cuda.synchronize()

            start = time.perf_counter()

            sr = model(lr)

            if device.type == "cuda":
                torch.cuda.synchronize()

            elapsed = time.perf_counter() - start

            inference_times.append(elapsed)

            sr_image = tensor_to_image(sr)
            output_path = os.path.join(
                output_dir,
                os.path.basename(hr_path)
            )

            Image.fromarray(sr_image).save(output_path)

            if sr_image.shape != hr.shape:
                raise ValueError(
                    f"Output shape {sr_image.shape} "
                    f"does not match HR shape {hr.shape} "
                    f"for {os.path.basename(hr_path)}"
                )

            psnr = peak_signal_noise_ratio(
                hr,
                sr_image,
                data_range=255
            )

            ssim = structural_similarity(
                hr,
                sr_image,
                channel_axis=2,
                data_range=255
            )

            psnr_values.append(psnr)
            ssim_values.append(ssim)

            print(
                f"[{index + 1}/{len(pairs)}] "
                f"PSNR: {psnr:.4f} dB | "
                f"SSIM: {ssim:.4f} | "
                f"Time: {elapsed:.6f}s"
            )

    print("\n========== SPAN QAT Results ==========")
    print(f"Images evaluated: {len(pairs)}")
    print(f"Average PSNR: {np.mean(psnr_values):.4f} dB")
    print(f"Average SSIM: {np.mean(ssim_values):.4f}")
    print(
        f"Average inference time: "
        f"{np.mean(inference_times):.6f} seconds"
    )
    print(
        f"Total inference time: "
        f"{np.sum(inference_times):.4f} seconds"
    )
    print("======================================")


# --------------------------------------------------
# Main
# --------------------------------------------------

if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--original_checkpoint",
        type=str,
        default="model_zoo/SPAN.pth"
    )

    parser.add_argument(
    "--output_dir",
    type=str,
    default="results/SPAN_QAT"
)

    parser.add_argument(
        "--qat_checkpoint",
        type=str,
        default="model_zoo/SPAN_QAT.pth"
    )

    parser.add_argument(
        "--lr_dir",
        type=str,
        default="datasets/DIV2K_LSDIR_valid_LR"
    )

    parser.add_argument(
        "--hr_dir",
        type=str,
        default="datasets/DIV2K_LSDIR_valid_HR"
    )

    parser.add_argument(
        "--max_images",
        type=int,
        default=100
    )

    args = parser.parse_args()

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Device:", device)

    model = load_qat_model(
        args.original_checkpoint,
        args.qat_checkpoint,
        device
    )

    evaluate_dataset(
        model=model,
        output_dir=args.output_dir,
        lr_dir=args.lr_dir,
        hr_dir=args.hr_dir,
        device=device,
        max_images=args.max_images
    )
