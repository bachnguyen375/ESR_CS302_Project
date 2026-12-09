import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import Function


class FakeQuantizeSTE(Function):
    """
    Fake quantization using a straight-through estimator (STE).
    Forward simulates INT8 quantization; backward approximates
    the gradient as identity within the quantization range.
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
    Moving-average observer with fake quantization.

    Activations: per-tensor affine INT8.
    Weights: per-output-channel symmetric INT8.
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
        self.observer_enabled.zero_()

    def enable_observer(self):
        self.observer_enabled.fill_(1)

    def enable_fake_quant(self):
        self.fake_quant_enabled.fill_(1)

    def disable_fake_quant(self):
        self.fake_quant_enabled.zero_()


class QATConv2d(nn.Module):
    """
    Conv2d with activation and weight fake quantization.
    Original convolution parameters are retained and fine-tuned.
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
    return replace_convs_with_qat(model)


def freeze_observers(model):

    for module in model.modules():

        if isinstance(module, MovingRangeFakeQuant):
            module.freeze_observer()
            module.enable_fake_quant()


def enable_observers(model):

    for module in model.modules():

        if isinstance(module, MovingRangeFakeQuant):
            module.enable_observer()
            module.enable_fake_quant()


def count_qat_convs(model):

    return sum(
        isinstance(module, QATConv2d)
        for module in model.modules()
    )
