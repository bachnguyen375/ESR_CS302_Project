import torch
from PIL import Image
import numpy as np

def load_rgb(path):
    """
    Load an image from the given path, convert it to RGB format,
    normalize pixel values to the range [0, 1], and convert it
    into a PyTorch tensor with shape (1, C, H, W).

    Args:
        path (str): Path to the input image.

    Returns:
        torch.Tensor: Normalized RGB image tensor with shape (1, 3, H, W).
    """
    image = Image.open(path).convert("RGB")
    image = np.asarray(image, dtype=np.float32) / 255.0

    tensor = torch.from_numpy(
        image.transpose(2, 0, 1).copy()
    ).unsqueeze(0)
    return tensor


def tensor_to_image(tensor):
    """
    Convert a PyTorch image tensor into a uint8 NumPy RGB image.

    The function removes the batch dimension, moves the tensor
    to CPU, clips pixel values to [0, 1], and scales them to
    the standard 8-bit image range [0, 255].

    Args:
        tensor (torch.Tensor): Image tensor with shape (1, C, H, W).

    Returns:
        np.ndarray: RGB image with shape (H, W, C) and dtype uint8.
    """
    image = tensor.squeeze(0).detach().cpu()
    image = image.clamp(0, 1).numpy()
    image = image.transpose(1, 2, 0)
    return np.round(image * 255.0).astype(np.uint8)