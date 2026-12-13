import torch
from PIL import Image
import numpy as np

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