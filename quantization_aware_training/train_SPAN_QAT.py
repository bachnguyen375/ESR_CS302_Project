import os
import sys
import glob
import argparse
import random

import numpy as np
from PIL import Image

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

# Rewire project root
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)
from models.SPAN import SPAN

from quantize_SPAN_QAT import (
    prepare_qat_model,
    freeze_observers,
    enable_observers,
    count_qat_convs,
)

# Configuration
TRAIN_HR_DIR = "datasets/DIV2K_train_HR"
CHECKPOINT_PATH = "model_zoo/SPAN.pth"
OUTPUT_DIR = "model_zoo"

SCALE = 4
HR_PATCH_SIZE = 128
BATCH_SIZE = 8
EPOCHS = 10
LEARNING_RATE = 1e-5
FREEZE_OBSERVER_EPOCH = 15
NUM_WORKERS = 0


# Dataset
class SRTrainingDataset(Dataset):
    """
    Dataset for training a super-resolution model using paired LR-HR images.

    Original high-resolution (HR) images are loaded, normalized to [0, 1],
    and randomly cropped into fixed-size patches. Corresponding low-resolution
    (LR) patches are generated through bicubic downsampling.

    Each sample returns an LR-HR tensor pair for supervised training.

    Args:
        image_dir (str): Directory containing HR training images.
        scale (int): Downscaling factor used to generate LR images.
        patch_size (int): Spatial size of the HR training patches.

    Returns:
        lr (torch.Tensor): LR image tensor with shape
            (3, patch_size // scale, patch_size // scale).
        hr (torch.Tensor): HR image tensor with shape
            (3, patch_size, patch_size).
    """
    def __init__(self, image_dir, scale=4, patch_size=128):
        self.image_paths = sorted(
            glob.glob(os.path.join(image_dir, "*.png"))
        )

        self.scale = scale
        self.patch_size = patch_size

        if not self.image_paths:
            raise RuntimeError(
                f"No PNG images found in {image_dir}"
            )

        if patch_size % scale != 0:
            raise ValueError(
                "HR patch size must be divisible by scale."
            )

    def __len__(self):
        """Return the total number of training images."""
        return len(self.image_paths)

    def __getitem__(self, index):
        """
        Load an image and generate a randomly cropped LR-HR training pair.

        Args:
            index (int): Index of the HR image to load.

        Returns:
            tuple: Bicubic-downsampled LR tensor and original HR tensor.
        """
        image = Image.open(
            self.image_paths[index]
        ).convert("RGB")

        image = np.asarray(
            image,
            dtype=np.float32
        ) / 255.0

        h, w, _ = image.shape

        # Ensure the image is large enough.
        if h < self.patch_size or w < self.patch_size:
            raise ValueError(
                f"Image too small: {self.image_paths[index]}"
            )

        # Random HR crop.
        top = random.randint(
            0, h - self.patch_size
        )

        left = random.randint(
            0, w - self.patch_size
        )

        hr = image[
            top:top + self.patch_size,
            left:left + self.patch_size
        ]

        # Convert HWC to CHW.
        hr = torch.from_numpy(
            hr.transpose(2, 0, 1).copy()
        )

        # Generate LR using bicubic downsampling.
        lr = F.interpolate(
            hr.unsqueeze(0),
            size=(
                self.patch_size // self.scale,
                self.patch_size // self.scale
            ),
            mode="bicubic",
            align_corners=False
        ).squeeze(0)

        return lr, hr


# Checkpoint loading
def load_pretrained_model(checkpoint_path, device):
    """
    Load a pretrained FP32 SPAN model from a checkpoint.

    Supports multiple checkpoint formats, including params_ema, params,
    state_dict, and raw state dictionaries. Removes the DataParallel
    'module.' prefix when present and infers the feature channel count
    from the checkpoint weights.

    Args:
        checkpoint_path (str): Path to the pretrained SPAN checkpoint.
        device (torch.device): Device on which the model will be loaded.

    Returns:
        SPAN: Pretrained SPAN model loaded onto the specified device.
    """
    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu"
    )

    if "params_ema" in checkpoint:
        state_dict = checkpoint["params_ema"]

    elif "params" in checkpoint:
        state_dict = checkpoint["params"]

    elif "state_dict" in checkpoint:
        state_dict = checkpoint["state_dict"]

    else:
        state_dict = checkpoint

    # Remove DataParallel prefix if present.
    state_dict = {
        key.replace("module.", "", 1)
        if key.startswith("module.") else key: value
        for key, value in state_dict.items()
    }

    # Infer feature_channels from the checkpoint.
    feature_channels = state_dict[
        "conv_1.eval_conv.weight"
    ].shape[0]

    model = SPAN(
        num_in_ch=3,
        num_out_ch=3,
        feature_channels=feature_channels,
        upscale=4
    )

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu"
    )

    if "params_ema" in checkpoint:
        state_dict = checkpoint["params_ema"]

    elif "params" in checkpoint:
        state_dict = checkpoint["params"]

    elif "state_dict" in checkpoint:
        state_dict = checkpoint["state_dict"]

    else:
        state_dict = checkpoint

    # Remove DataParallel prefix if present.
    state_dict = {
        key.replace("module.", "", 1)
        if key.startswith("module.") else key: value
        for key, value in state_dict.items()
    }

    model.load_state_dict(
        state_dict,
        strict=True
    )

    return model.to(device)


# Training
def train(args):
    """
    Perform Quantization-Aware Training (QAT) on a pretrained SPAN model.

    The training pipeline:
        1. Select the available computation device (CUDA or CPU).
        2. Load pretrained FP32 SPAN weights.
        3. Replace eligible convolution layers with QAT-compatible wrappers.
        4. Generate LR-HR training pairs through random cropping and
           bicubic downsampling.
        5. Fine-tune the model using L1 reconstruction loss.
        6. Freeze quantization observers after the specified epoch.
        7. Save model and optimizer checkpoints after every epoch.

    Args:
        args (argparse.Namespace): Training configuration containing
            dataset paths, checkpoint settings, optimization parameters,
            and QAT observer settings.
    """
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    os.makedirs(args.output_dir, exist_ok=True)

    print("Device:", device)

    # 1. Load pretrained FP32 model.
    model = load_pretrained_model(
        args.checkpoint,
        device
    )

    print("Pretrained SPAN loaded.")

    # 2. Replace Conv2d layers with QAT wrappers.
    model = prepare_qat_model(model)
    print("QAT convolution layers:", count_qat_convs(model))
    model.train()

    # 3. Dataset.
    dataset = SRTrainingDataset(
        args.train_dir,
        scale=args.scale,
        patch_size=args.patch_size
    )

    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        drop_last=True
    )

    if len(loader) == 0:
        raise RuntimeError(
            "No training batches. Check dataset size and batch size."
        )

    # 4. Optimizer.
    optimizer = torch.optim.Adam(
        [
            p for p in model.parameters()
            if p.requires_grad
        ],
        lr=args.lr
    )

    criterion = nn.L1Loss()

    # 5. Training loop.
    for epoch in range(args.epochs):

        model.train()

        if epoch >= args.freeze_epoch:
            freeze_observers(model)
            print("Observers frozen.")

        else:
            enable_observers(model)

        running_loss = 0.0

        for step, (lr, hr) in enumerate(loader):

            lr = lr.to(device)
            hr = hr.to(device)

            optimizer.zero_grad(set_to_none=True)

            sr = model(lr)

            # Keep output in valid image range for loss.
            loss = criterion(
                sr.clamp(0.0, 1.0),
                hr
            )

            loss.backward()
            optimizer.step()

            running_loss += loss.item()

            if (step + 1) % 20 == 0:
                print(
                    f"Epoch [{epoch + 1}/{args.epochs}] "
                    f"Step [{step + 1}/{len(loader)}] "
                    f"Loss: {loss.item():.6f}"
                )

        avg_loss = running_loss / len(loader)

        print(
            f"Epoch [{epoch + 1}/{args.epochs}] "
            f"Average Loss: {avg_loss:.6f}"
        )

        # Save checkpoint every epoch.
        checkpoint_path = os.path.join(
            args.output_dir,
            f"span_qat_epoch_{epoch + 1}.pth"
        )

        torch.save(
            {
                "epoch": epoch + 1,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "loss": avg_loss,
                "scale": args.scale,
            },
            checkpoint_path
        )

        print("Saved:", checkpoint_path)


# Main
if __name__ == "__main__":
    """
    Parse command-line arguments and launch QAT training.
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_dir", type=str, default=TRAIN_HR_DIR)
    parser.add_argument("--checkpoint", type=str, default=CHECKPOINT_PATH)
    parser.add_argument("--output_dir", type=str, default=OUTPUT_DIR)
    parser.add_argument("--scale", type=int, default=SCALE)
    parser.add_argument("--patch_size", type=int, default=HR_PATCH_SIZE)
    parser.add_argument("--batch_size", type=int, default=BATCH_SIZE)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--lr", type=float, default=LEARNING_RATE)
    parser.add_argument("--freeze_epoch", type=int, default=FREEZE_OBSERVER_EPOCH)
    parser.add_argument("--num_workers", type=int, default=NUM_WORKERS)

    args = parser.parse_args()

    train(args)
