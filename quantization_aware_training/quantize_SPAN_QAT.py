import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import Function

"""
Fake quantization using a straight-through estimator (STE).
Forward simulates INT8 quantization; backward approximates
the gradient as identity within the quantization range.
"""
class FakeQuantizeSTE(Function):
    """
    Apply simulated quantization and dequantization using a
    Straight-Through Estimator (STE).

    The forward pass simulates integer quantization by rounding
    and clamping floating-point values to the specified INT8 range.
    The quantized values are then dequantized back into floating point.

    During backpropagation, the STE approximates the gradient as
    an identity function, allowing gradients to flow through the
    non-differentiable rounding operation.

    Args:
        x (torch.Tensor): Input floating-point tensor.
        scale (torch.Tensor): Quantization scaling factor.
        zero_point (torch.Tensor): Quantization zero-point.
        qmin (int): Minimum representable quantized value.
        qmax (int): Maximum representable quantized value.
        axis (int): Quantization axis. A negative value indicates
            per-tensor quantization; otherwise, per-channel quantization.

    Returns:
        torch.Tensor: Fake-quantized floating-point tensor.
    """

    @staticmethod
    def forward(ctx, x, scale, zero_point, qmin, qmax, axis):
        if axis >= 0:
            shape = [1] * x.ndim
            shape[axis] = -1
            scale = scale.reshape(shape)
            zero_point = zero_point.reshape(shape)

        q = torch.round(x / scale + zero_point)
        q = torch.clamp(q, qmin, qmax)

        return (q - zero_point) * scale

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output, None, None, None, None, None


class MovingRangeFakeQuant(nn.Module):
    """
    Moving-average observer with simulated quantization.

    Tracks the minimum and maximum values of input tensors to
    dynamically estimate quantization parameters (scale and zero-point).

    Supports two quantization configurations:
        - Activations: Per-tensor affine INT8 quantization.
        - Weights: Per-output-channel symmetric INT8 quantization.

    The observer uses an exponential moving average to update
    the estimated value range during training.

    Args:
        channels (int, optional): Number of output channels.
            If provided, enables per-channel quantization.
        symmetric (bool): Whether to use symmetric quantization.
        momentum (float): Moving-average update factor.
        qmin (int): Minimum quantized value.
        qmax (int): Maximum quantized value.

    Buffers:
        min_val: Observed minimum values.
        max_val: Observed maximum values.
        scale: Calculated quantization scaling factor.
        zero_point: Calculated quantization zero-point.
        observer_enabled: Controls range observation.
        fake_quant_enabled: Controls fake quantization.
        initialized: Indicates whether the observer has received data.
    """
    
    def __init__(
        self,
        channels=None,
        symmetric=False,
        momentum=0.01,
        qmin=-128,
        qmax=127
    ):
        super().__init__()

        self.symmetric = symmetric
        self.momentum = momentum
        self.qmin = qmin
        self.qmax = qmax
        self.axis = 0 if channels is not None else -1

        shape = (channels,) if channels is not None else ()

        self.register_buffer(
            "min_val",
            torch.full(shape, float("inf"))
        )
        self.register_buffer(
            "max_val",
            torch.full(shape, float("-inf"))
        )
        self.register_buffer(
            "scale",
            torch.ones(shape, dtype=torch.float32)
        )
        self.register_buffer(
            "zero_point",
            torch.zeros(shape, dtype=torch.int8)
        )

        self.register_buffer(
            "observer_enabled",
            torch.tensor(1, dtype=torch.uint8)
        )
        self.register_buffer(
            "fake_quant_enabled",
            torch.tensor(1, dtype=torch.uint8)
        )
        self.register_buffer(
            "initialized",
            torch.tensor(False)
        )

    def _reduce(self, x):
        """
        Calculate minimum and maximum values for observation.

        Per-tensor mode reduces across all dimensions.
        Per-channel mode reduces across every dimension except
        the specified quantization axis.

        Args:
            x (torch.Tensor): Input tensor.

        Returns:
            tuple: Observed minimum and maximum values.
        """
        x = x.detach()

        if self.axis < 0:
            return x.amin(), x.amax()

        dims = tuple(
            i for i in range(x.ndim)
            if i != self.axis
        )

        return (
            x.amin(dim=dims),
            x.amax(dim=dims)
        )

    @torch.no_grad()
    def _update_observer(self, x):
        """
        Update observed ranges and calculate quantization parameters.

        The first observation initializes the minimum and maximum.
        Subsequent observations update the ranges using an exponential
        moving average controlled by the momentum parameter.

        For symmetric quantization, the range is centered around zero.
        For affine quantization, the zero-point is calculated to
        accommodate asymmetric value distributions.

        Args:
            x (torch.Tensor): Tensor being observed.
        """
        current_min, current_max = self._reduce(x)
        current_min = current_min.to(
            self.min_val.device,
            dtype=torch.float32
        )
        current_max = current_max.to(
            self.max_val.device,
            dtype=torch.float32
        )

        if not bool(self.initialized.item()):
            self.min_val.copy_(current_min)
            self.max_val.copy_(current_max)
            self.initialized.fill_(True)

        else:
            self.min_val.lerp_(
                current_min,
                self.momentum
            )
            self.max_val.lerp_(
                current_max,
                self.momentum
            )

        eps = torch.finfo(torch.float32).eps

        if self.symmetric:

            bound = torch.maximum(
                self.min_val.abs(),
                self.max_val.abs()
            )

            scale = torch.clamp(
                bound / 127.0,
                min=eps
            )

            zero_point = torch.zeros_like(
                scale,
                dtype=torch.int8
            )

        else:

            scale = torch.clamp(
                (self.max_val - self.min_val)
                / float(self.qmax - self.qmin),
                min=eps
            )

            zero_point_fp = torch.round(
                self.qmin - self.min_val / scale
            )

            zero_point = torch.clamp(
                zero_point_fp,
                self.qmin,
                self.qmax
            ).to(torch.int8)

        self.scale.copy_(scale)
        self.zero_point.copy_(zero_point)

    def forward(self, x):
        """
        Observe the input and apply fake quantization when enabled.

        Observation occurs only during training and when the observer
        is enabled. Fake quantization can be independently disabled.

        Args:
            x (torch.Tensor): Input floating-point tensor.

        Returns:
            torch.Tensor: Original or fake-quantized tensor.
        """
        if self.training and bool(
            self.observer_enabled.item()
        ):
            self._update_observer(x)

        if not bool(self.fake_quant_enabled.item()):
            return x

        if not bool(self.initialized.item()):
            return x

        return FakeQuantizeSTE.apply(
            x,
            self.scale,
            self.zero_point,
            self.qmin,
            self.qmax,
            self.axis
        )

    def freeze_observer(self):
        """Stop updating the observed minimum and maximum values"""
        self.observer_enabled.zero_()

    def enable_observer(self):
        """Resume updating the observed quantization ranges"""
        self.observer_enabled.fill_(1)

    def enable_fake_quant(self):
        """Enable simulated quantization during forward passes"""
        self.fake_quant_enabled.fill_(1)

    def disable_fake_quant(self):
        """Disable simulated quantization and return original values"""
        self.fake_quant_enabled.zero_()


class QATConv2d(nn.Module):
    """
    Quantization-Aware Training wrapper for nn.Conv2d.

    Preserves the original convolution weights and bias as trainable
    floating-point parameters while simulating INT8 quantization
    during forward propagation.

    Three fake quantization modules are applied:
        1. Input fake quantization: Per-tensor affine quantization.
        2. Weight fake quantization: Per-output-channel symmetric quantization.
        3. Output fake quantization: Per-tensor affine quantization.

    The convolution itself is performed using floating-point operations
    with fake-quantized inputs and weights.

    Args:
        conv (nn.Conv2d): Original convolution layer.

    Returns:
        torch.Tensor: Fake-quantized convolution output.
    """
    def __init__(self, conv):

        super().__init__()

        self.conv = conv

        self.conv.weight.requires_grad_(True)

        if self.conv.bias is not None:
            self.conv.bias.requires_grad_(True)

        self.input_fake_quant = MovingRangeFakeQuant()

        self.weight_fake_quant = MovingRangeFakeQuant(
            channels=conv.out_channels,
            symmetric=True,
            qmin=-127,
            qmax=127
        )

        self.output_fake_quant = MovingRangeFakeQuant()

    def forward(self, x):

        x = self.input_fake_quant(x)

        weight = self.weight_fake_quant(
            self.conv.weight
        )

        output = F.conv2d(
            x,
            weight,
            self.conv.bias,
            self.conv.stride,
            self.conv.padding,
            self.conv.dilation,
            self.conv.groups
        )

        return self.output_fake_quant(output)


def replace_convs_with_qat(module):
    """
    Recursively replace nn.Conv2d layers with QATConv2d wrappers.

    Existing QATConv2d modules are skipped to prevent double wrapping.
    Other child modules are recursively inspected for convolution layers.

    Args:
        module (nn.Module): Model or submodule to modify.

    Returns:
        nn.Module: Model with eligible convolution layers replaced.
    """
    for name, child in list(module.named_children()):

        if isinstance(child, QATConv2d):
            continue

        if isinstance(child, nn.Conv2d):

            setattr(
                module,
                name,
                QATConv2d(child)
            )

        else:
            replace_convs_with_qat(child)

    return module


def prepare_qat_model(model):
    """
    Prepare a pretrained model for Quantization-Aware Training.

    Replaces eligible Conv2d layers with QAT-compatible wrappers
    while retaining their pretrained weights and biases.

    Args:
        model (nn.Module): Pretrained floating-point model.

    Returns:
        nn.Module: Model prepared for QAT.
    """
    return replace_convs_with_qat(model)


def freeze_observers(model):
    """
    Freeze quantization observers throughout the model.

    Stops updating activation and weight ranges while keeping
    fake quantization enabled. This allows the model to continue
    fine-tuning with fixed quantization parameters.

    Args:
        model (nn.Module): QAT-prepared model.
    """
    for module in model.modules():

        if isinstance(module, MovingRangeFakeQuant):
            module.freeze_observer()
            module.enable_fake_quant()


def enable_observers(model):
    """
    Enable quantization observers throughout the model.

    Resumes updating activation and weight ranges using incoming
    tensors while keeping fake quantization enabled.

    Args:
        model (nn.Module): QAT-prepared model.
    """
    for module in model.modules():

        if isinstance(module, MovingRangeFakeQuant):
            module.enable_observer()
            module.enable_fake_quant()


def count_qat_convs(model):
    """
    Count the number of QAT-wrapped convolution layers.

    Args:
        model (nn.Module): Model to inspect.

    Returns:
        int: Total number of QATConv2d modules.
    """
    return sum(
        isinstance(module, QATConv2d)
        for module in model.modules()
    )
