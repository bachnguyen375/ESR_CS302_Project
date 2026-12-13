import os
import sys
import torch
import numpy as np
from PIL import Image

sys.path.insert(0,os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from models.SPAN import load_model, prepare_span_for_export

DEVICE = torch.device("cpu")
IMAGE_PATH = "datasets/DIV2K_LSDIR_valid_HR/0801.png"
CHECKPOINT = "model_zoo/SPAN.pth"
OUTPUT_PATH = "model_zoo/SPAN.onnx"

"""
Exports the pretrained SPAN model into ONNX format for deployment and inference.
The script loads the trained checkpoint, prepares the model for ONNX export, and sets it to evaluation mode.
The dummy input is converted into a normalized NCHW tensor and used to trace the model during ONNX export. 

@author: Bach
"""
def export_span():
    model = load_model(CHECKPOINT, DEVICE)
    model = prepare_span_for_export(model)
    model.eval()

    img = Image.open(IMAGE_PATH).convert("RGB")
    lr_img = img.resize((img.width // 4, img.height // 4), Image.Resampling.BICUBIC)
    lr_array = np.asarray(lr_img, dtype=np.float32) / 255.0
    dummy_input = torch.from_numpy(lr_array.transpose(2, 0, 1)).unsqueeze(0)

    torch.onnx.export(
        model,
        dummy_input,
        OUTPUT_PATH,
        input_names=["lr"],
        output_names=["sr"],
        opset_version=17,
        do_constant_folding=True,
        dynamic_axes={
            "lr": {
                0: "batch",
                2: "height",
                3: "width"
            },
            "sr": {
                0: "batch",
                2: "output_height",
                3: "output_width"
            }
        },
        dynamo=False
    )

    print(f"Exported SPAN to {OUTPUT_PATH}")


if __name__ == "__main__":
    export_span()
