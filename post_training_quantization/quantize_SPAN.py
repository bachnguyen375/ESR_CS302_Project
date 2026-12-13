import os
import glob
import numpy as np
from PIL import Image

from onnxruntime.quantization import (
    CalibrationDataReader,
    quantize_static,
    QuantFormat,
    QuantType,
    CalibrationMethod
)

"""
Performs static INT8 Post-Training Quantization (PTQ) on the exported SPAN ONNX model.
The script loads calibration images, normalizes them, and converts them from HWC to NCHW format to match the model's input requirements.
A CalibrationDataReader supplies these images to ONNX Runtime, which collects activation statistics using MinMax calibration.
The model is quantized using the QDQ format, with INT8 weights and activations. 
The quantized model is saved as SPAN_int8.onnx for subsequent evaluation and comparison against the original FP32 model.

@author: Bach
"""
class SPANCalibrationReader(CalibrationDataReader):

    def __init__(
        self,
        image_dir,
        input_name="lr",
        max_images=100
    ):
        self.input_name = input_name

        image_paths = sorted(
            glob.glob(os.path.join(image_dir, "*.png"))
        )[:max_images]

        self.data = []

        for path in image_paths:

            img = Image.open(path).convert("RGB")

            img_array = np.asarray(
                img,
                dtype=np.float32
            ) / 255.0

            # HWC -> NCHW
            img_array = np.transpose(
                img_array,
                (2, 0, 1)
            )

            img_array = np.expand_dims(
                img_array,
                axis=0
            )

            self.data.append({
                self.input_name: img_array
            })

        self.iterator = iter(self.data)

        print(f"Calibration images: {len(self.data)}")

    def get_next(self):
        return next(self.iterator, None)

    def rewind(self):
        self.iterator = iter(self.data)


def quantize_span(
    onnx_path,
    output_path,
    calibration_dir,
    num_images=100
):

    calibration_reader = SPANCalibrationReader(
        image_dir=calibration_dir,
        max_images=num_images
    )

    quantize_static(
        model_input=onnx_path,
        model_output=output_path,
        calibration_data_reader=calibration_reader,

        quant_format=QuantFormat.QDQ,

        activation_type=QuantType.QInt8,
        weight_type=QuantType.QInt8,

        calibrate_method=CalibrationMethod.MinMax,

        per_channel=True,

        op_types_to_quantize=["Conv"],

        extra_options={
            "ActivationSymmetric": False,
            "WeightSymmetric": True
        }
    )

    print(f"INT8 model saved to: {output_path}")


if __name__ == "__main__":
    quantize_span(
        onnx_path="model_zoo/SPAN.onnx",
        output_path="model_zoo/SPAN_int8.onnx",
        calibration_dir="datasets/DIV2K_LSDIR_valid_LR",
        num_images=10
    )
