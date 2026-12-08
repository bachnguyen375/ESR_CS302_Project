import torch
import os
import sys

sys.path.insert(
    0,
    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)

from models.SPAN import load_model, prepare_span_for_export

DEVICE = torch.device("cpu")

CHECKPOINT = "model_zoo/SPAN.pth"
OUTPUT_PATH = "model_zoo/SPAN_int8.onnx"

def export_span():

    model = load_model(CHECKPOINT, DEVICE)
    model = prepare_span_for_export(model)

    model.eval()

    # Dummy LR image: RGB, normalized [0, 1]
    dummy_input = torch.randn(1, 3, 64, 64)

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
