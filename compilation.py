import os
import sys
import argparse
import subprocess
import torch


# Model Configuration
MODELS = {
    0: {
        "name": "bicubic",
        "script": "models/bicubic.py",
        "device_support": False, # If true, run on mps
    },

    1: {
        "name": "lanczos",
        "script": "models/lanczos.py",
        "device_support": False,
    },

    2: {
        "name": "span",
        "script": "models/SPAN.py",
        "device_support": False,
    },

    3: {
        "name": "span_int8",
        "script": "post_training_quantization/evaluate_PTQ.py",
        "device_support": False,
    },

    4: {
        "name": "span_qat",
        "script": "quantization_aware_training/evaluate_QAT.py",
        "device_support": False,
    }
}

# Device Selection
def select_device(requested_device):
    if requested_device == "auto":
        if torch.cuda.is_available():
            return "cuda"
        elif (
            hasattr(torch.backends, "mps")
            and torch.backends.mps.is_available()
        ):
            return "mps"
        return "cpu"
    
    if requested_device == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable.")
    elif requested_device == "mps":
        if not torch.backends.mps.is_available():
            raise RuntimeError("MPS is unavailable.")
    return requested_device

# Run Selected Algorithm
def run_model(args):

    if args.model_id not in MODELS:
        raise ValueError(
            f"Invalid model ID: {args.model_id}"
        )

    model = MODELS[args.model_id]

    script = model["script"]
    model_name = model["name"]

    if not os.path.isfile(script):
        raise FileNotFoundError(
            f"Cannot find algorithm: {script}"
        )

    device = select_device(args.device)

    # Bicubic uses NumPy and runs on CPU
    if model["device_support"]:
        device = select_device(args.device)
    else:
        device = "cpu"

    output_dir = os.path.join(
        args.save_dir,
        model_name
    )

    os.makedirs(output_dir, exist_ok=True)

    # Logging
    print("\n======================================")
    print("          ESR EVALUATION")
    print("======================================")
    print(f"Model ID:  {args.model_id}")
    print(f"Model:     {model_name}")
    print(f"Device:    {device}")
    print(f"Dataset:   {args.data_dir}")
    print(f"Output:    {output_dir}")
    print(f"Scale:     x{args.scale}")
    print("======================================\n")

    # Construct execution command
    command = [
        sys.executable,
        script,
        "--dataset", args.data_dir,
        "--output", output_dir,
        "--scale", str(args.scale),
        "--num_images", str(args.num_images),
    ]

    # Pass device to GPU-supported algorithms
    if model["device_support"]:
        command.extend([
            "--device", device
        ])

    subprocess.run(
        command,
        check=True
    )

    print(f"\nFinished evaluating {model_name}.")


# Main
def main():
    parser = argparse.ArgumentParser(
        description="ESR Evaluation Controller"
    )
    parser.add_argument(
        "--data_dir",
        type=str,
        required=True
    )
    parser.add_argument(
        "--save_dir",
        type=str,
        default="./results"
    )
    parser.add_argument(
        "--model_id",
        type=int,
        required=True
    )
    parser.add_argument(
        "--scale",
        type=int,
        default=4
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
        choices=["auto", "cpu", "cuda", "mps"]
    )
    args = parser.parse_args()
    run_model(args)


if __name__ == "__main__":
    main()
