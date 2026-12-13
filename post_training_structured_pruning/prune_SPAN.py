import os
import sys
import argparse
import torch
import torch.nn as nn

PROJECT_ROOT = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)
sys.path.insert(0, PROJECT_ROOT)

from models.SPAN import SPAN


def load_checkpoint(checkpoint_path):
    """Load the original pretrained SPAN checkpoint."""
    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=False
    )

    if "params_ema" in checkpoint:
        state_dict = checkpoint["params_ema"]
    elif "params" in checkpoint:
        state_dict = checkpoint["params"]
    elif "state_dict" in checkpoint:
        state_dict = checkpoint["state_dict"]
    else:
        state_dict = checkpoint

    state_dict = {
        key.replace("module.", "", 1)
        if key.startswith("module.") else key: value
        for key, value in state_dict.items()
    }

    return state_dict


def calculate_channel_importance(state_dict, num_channels):
    """
    Calculate global channel importance using L1-norm.

    Aggregate output-filter importance from:
    conv_1, all SPAB1 convolutions, and conv_2.
    """

    importance = torch.zeros(num_channels)

    layer_names = ["conv_1"]

    for block_idx in range(1, 7):
        for conv_idx in range(1, 4):
            layer_names.append(
                f"block_{block_idx}.c{conv_idx}_r"
            )

    layer_names.append("conv_2")

    for layer_name in layer_names:
        weight = state_dict[
            f"{layer_name}.eval_conv.weight"
        ]

        importance += weight.abs().sum(dim=(1, 2, 3))

    return importance


def select_channels(importance, keep_channels):
    """Select the most important channels."""
    indices = torch.argsort(
        importance,
        descending=True
    )[:keep_channels]

    return torch.sort(indices).values


def build_pruned_model(state_dict, keep_indices):
    """
    Construct a smaller SPAN architecture and transfer
    the selected pretrained weights.
    """

    new_width = len(keep_indices)

    original_model = SPAN(
        num_in_ch=3,
        num_out_ch=3,
        feature_channels=new_width,
        upscale=4
    )

    original_state = state_dict
    pruned_state = original_model.state_dict()

    idx = keep_indices

    def slice_conv(key, output_idx, input_idx):
        weight = original_state[key + ".weight"]

        weight = weight.index_select(0, output_idx)
        weight = weight.index_select(1, input_idx)

        pruned_state[key + ".weight"] = weight.clone()

        bias_key = key + ".bias"

        if bias_key in original_state:
            pruned_state[bias_key] = (
                original_state[bias_key]
                .index_select(0, output_idx)
                .clone()
            )

    # Initial convolution: RGB -> feature channels
    slice_conv(
        "conv_1.eval_conv",
        idx,
        torch.arange(3)
    )

    # Six SPAB blocks, each containing three convolutions
    for block_idx in range(1, 7):
        for conv_idx in range(1, 4):
            key = (
                f"block_{block_idx}."
                f"c{conv_idx}_r.eval_conv"
            )

            slice_conv(key, idx, idx)

    # Concatenation: four feature groups
    cat_weight = original_state["conv_cat.weight"]

    cat_input_idx = torch.cat([
        idx,
        idx + 28,
        idx + 56,
        idx + 84
    ])

    pruned_state["conv_cat.weight"] = (
        cat_weight
        .index_select(0, idx)
        .index_select(1, cat_input_idx)
        .clone()
    )

    pruned_state["conv_cat.bias"] = (
        original_state["conv_cat.bias"]
        .index_select(0, idx)
        .clone()
    )

    # Final convolution
    slice_conv(
        "conv_2.eval_conv",
        idx,
        idx
    )

    # Upsampler: retain all 48 output channels
    up_weight = original_state["upsampler.0.weight"]

    pruned_state["upsampler.0.weight"] = (
        up_weight
        .index_select(1, idx)
        .clone()
    )

    pruned_state["upsampler.0.bias"] = (
        original_state["upsampler.0.bias"].clone()
    )

    original_model.load_state_dict(
        pruned_state,
        strict=True
    )

    original_model.eval()

    return original_model


def main():
    parser = argparse.ArgumentParser(
        description="Post-training structured channel pruning for SPAN"
    )

    parser.add_argument(
        "--checkpoint",
        default="model_zoo/SPAN.pth"
    )

    parser.add_argument(
        "--keep_channels",
        type=int,
        default=20
    )

    parser.add_argument(
        "--output",
        default="model_zoo/SPAN_pruned_24.pth"
    )

    args = parser.parse_args()

    if not 1 <= args.keep_channels <= 28:
        parser.error("keep_channels must be between 1 and 28.")

    state_dict = load_checkpoint(args.checkpoint)

    importance = calculate_channel_importance(
        state_dict,
        num_channels=28
    )

    keep_indices = select_channels(
        importance,
        args.keep_channels
    )

    model = build_pruned_model(
        state_dict,
        keep_indices
    )

    os.makedirs(
        os.path.dirname(args.output) or ".",
        exist_ok=True
    )

    torch.save(model.state_dict(), args.output)

    parameters = sum(
        parameter.numel()
        for parameter in model.parameters()
    )

    print("\n========== SPAN Pruning Results ==========")
    print("Original feature channels: 28")
    print("Remaining feature channels:", args.keep_channels)
    print("Pruned channel indices:", keep_indices.tolist())
    print("Pruned model parameters:", parameters)
    print("Saved checkpoint:", args.output)
    print("==========================================")

    # Dummy inference test
    with torch.inference_mode():
        dummy_input = torch.rand(1, 3, 32, 32)
        output = model(dummy_input)

    print("Dummy input shape:", tuple(dummy_input.shape))
    print("Output shape:", tuple(output.shape))
    print("Pruned model inference: SUCCESS")


if __name__ == "__main__":
    main()
