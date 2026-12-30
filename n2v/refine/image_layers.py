"""
A PyTorch network with convolutions as layers, for the proofs with forward passes of `n2v.nn.forward_bounds`.

`n2v.refine.graph` multiplies the operations of a network out as matrices, which takes minutes and many gigabytes for a
network such as VGG16. `image_layers` keeps each layer as it is and knows fewer kinds of them: convolutions, Linear
layers, normalizations with stored statistics, ReLUs, maxima and means over windows, sums of two values, arithmetic
with stored numbers, and everything that only moves entries.

A weight is a number of the network, or the result of at most four roundings of such numbers. The second kind is
marked (`Op.exact`), and the bounds then allow 16 errors of the size 2^-53 for it.
"""

import math
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.fx as fx
import torch.nn as nn
from onnx2torch.node_converters.binary_math_operations import OnnxBinaryMathOperation, _onnx_div
from onnx2torch.node_converters.constant import OnnxConstant
from onnx2torch.node_converters.global_average_pool import OnnxGlobalAveragePoolWithKnownInputShape
from onnx2torch.node_converters.matmul import OnnxMatMul

from n2v.errors import UnsupportedError
from n2v.nn.conv_bounds import ConvNet, Op
from n2v.nn.function_calls import MemoryWatch
from n2v.nn.reach import constants_as_layers, is_inference_identity_function
from n2v.refine.chain import _Values
from n2v.refine.graph import _DROPOUTS, _LEAST, _MOVES, _MOVING_CALLS, _SHAPE_CALLS

_MOST_ENTRIES = 2**26           # of a mean that is written as a convolution

Value = Tuple[int, Tuple[int, ...]]             # the number of a value and its shape with the batch axis


def _inner(full) -> Tuple[int, ...]:
    """The shape without a batch axis of length 1."""
    return tuple(full[1:]) if len(full) > 1 and full[0] == 1 else tuple(full)


def _pair(number) -> Tuple[int, int]:
    return (number, number) if isinstance(number, int) else tuple(number)


class _Reader:
    """Reads the nodes in their order. `of` holds the value of every node that depends on the input, `known` what the
    other nodes give."""

    def __init__(self, model: fx.GraphModule, known: Dict[fx.Node, Any], x: fx.Node):
        self.model, self.known = model, known
        full = tuple(known[x].shape)
        self.shapes: List[Tuple[int, ...]] = [_inner(full)]
        self.layers: List[Op] = []
        self.of: Dict[fx.Node, Value] = {x: (0, full)}

    def add(self, kind: str, of, full, **numbers) -> Value:
        for name in ("W", "b"):
            if name in numbers:
                x = numbers[name].abs()
                if not bool(torch.isfinite(x).all()) or bool(((x > 0) & (x < _LEAST)).any()):
                    raise UnsupportedError("a weight that is not finite, or nearly 0")
        self.shapes.append(_inner(full))
        self.layers.append(Op(kind, len(self.shapes) - 1, tuple(of), **numbers))
        return len(self.shapes) - 1, tuple(full)

    def scaled(self, value: Value, factor, shift, size=None, exact=True) -> Value:
        """factor * value + shift, with numbers that broadcast to the shape of the value."""
        number, full = value
        W, b, size = (torch.as_tensor(z, dtype=torch.float64).expand(full).reshape(_inner(full)).clone()
                      for z in (factor, shift, torch.as_tensor(shift).abs() if size is None else size))
        return self.add("scale", [number], full, W=W, b=b, size=size, exact=exact)

    def constant(self, node: fx.Node) -> torch.Tensor:
        """A stored number. One that the graph computes from others is a rounded result, and refused."""
        stored = node.op == "get_attr" or (
            node.op == "call_module" and type(self.model.get_submodule(node.target)) is OnnxConstant)
        value = self.known[node]
        if not stored or not isinstance(value, torch.Tensor) or not value.is_floating_point():
            raise UnsupportedError(f"the operand {node.name!r} is no stored number")
        return value.detach().double()

    def read(self, node: fx.Node) -> None:
        """Set the value of a node that depends on the input."""
        if node.target in _SHAPE_CALLS or node.target is getattr:
            return                              # a number of a shape, which `known` holds
        after = tuple(getattr(self.known[node], "shape", ()))
        if node.op == "call_module":
            self.of[node] = self.call(self.model.get_submodule(node.target), node, after)
        elif is_inference_identity_function(node):
            self.of[node] = self.of[node.args[0]]
        elif node.target in _MOVING_CALLS:
            function = getattr(torch.Tensor, node.target) if node.op == "call_method" else node.target
            self.of[node] = self.move(function, node)
        else:
            raise UnsupportedError(f"the call {getattr(node.target, '__name__', node.target)!r}")

    def call(self, module: nn.Module, node: fx.Node, after: Tuple[int, ...]) -> Value:
        kind = type(module)
        if kind in _MOVES or (kind in _DROPOUTS and not module.training):
            return self.move(module, node)
        if kind is OnnxBinaryMathOperation and module.broadcast is None and len(node.args) == 2:
            return self.arithmetic(module.math_op_function, node, after)
        if kind is OnnxMatMul and len(node.args) == 2 and node.args[0] in self.of and node.args[1] not in self.of:
            return self.product(self.of[node.args[0]], self.constant(node.args[1]).T, None, after)
        if len(node.args) == 1 and not node.kwargs and node.args[0] in self.of:
            value = self.of[node.args[0]]
            if kind is nn.ReLU:
                return self.add("relu", [value[0]], after)
            if kind is nn.Linear:
                return self.product(value, module.weight, module.bias, after)
            if kind is nn.Conv2d:
                return self.convolution(value, module, after)
            if kind in (nn.BatchNorm1d, nn.BatchNorm2d) and not module.training and module.running_mean is not None:
                return self.normalization(value, module)
            if kind is nn.MaxPool2d and not (module.return_indices or module.ceil_mode) and self.one_image(value) and (
                    _pair(module.padding) == (0, 0) and _pair(module.dilation) == (1, 1)):
                return self.add("maxpool", [value[0]], after, kernel=_pair(module.kernel_size),
                                stride=_pair(module.stride))
            if kind is nn.AvgPool2d and not module.ceil_mode and module.divisor_override is None and (
                    module.count_include_pad or _pair(module.padding) == (0, 0)) and self.one_image(value):
                return self.mean(value, _pair(module.kernel_size), _pair(module.stride), _pair(module.padding), after)
            if self.one_image(value) and (kind is OnnxGlobalAveragePoolWithKnownInputShape or (
                    kind is nn.AdaptiveAvgPool2d and module.output_size in (1, (1, 1)))):
                return self.mean(value, value[1][2:], value[1][2:], (0, 0), after)
        raise UnsupportedError(f"the module {kind.__name__} in this form")

    @staticmethod
    def one_image(value: Value) -> bool:
        return len(value[1]) == 4 and value[1][0] == 1

    def product(self, value: Value, weight: torch.Tensor, bias: Optional[torch.Tensor], after) -> Value:
        """weight @ value + bias, for a value that is one vector."""
        if len(self.shapes[value[0]]) != 1 or weight.dim() != 2:
            raise UnsupportedError("a Linear layer for an input that is no vector")
        W = weight.detach().double()
        b = torch.zeros(len(W), dtype=torch.float64) if bias is None else bias.detach().double()
        return self.add("linear", [value[0]], after, W=W, b=b, size=b.abs(), exact=True)

    def convolution(self, value: Value, module: nn.Conv2d, after) -> Value:
        if module.groups != 1 or _pair(module.dilation) != (1, 1):
            raise UnsupportedError("a convolution with groups or with dilation")
        if module.padding_mode != "zeros" or isinstance(module.padding, str) or not self.one_image(value):
            raise UnsupportedError(f"a convolution with the padding {module.padding!r}, {module.padding_mode}")
        W = module.weight.detach().double()
        b = torch.zeros(len(W), dtype=torch.float64) if module.bias is None else module.bias.detach().double()
        return self.add("conv", [value[0]], after, W=W, b=b, size=b.abs(), stride=_pair(module.stride),
                        pad=_pair(module.padding), exact=True)

    def normalization(self, value: Value, module: nn.Module) -> Value:
        mean, var = module.running_mean.double(), module.running_var.double()
        weight = torch.ones_like(mean) if module.weight is None else module.weight.detach().double()
        bias = torch.zeros_like(mean) if module.bias is None else module.bias.detach().double()
        factor = weight / torch.sqrt(var + module.eps)
        channels = [1, -1] + [1] * (len(value[1]) - 2)
        return self.scaled(value, *(z.reshape(channels) for z in (
            factor, bias - mean * factor, bias.abs() + mean.abs() * factor.abs())), exact=False)

    def mean(self, value: Value, kernel, stride, pad, after) -> Value:
        """The means over windows of each channel."""
        (number, full), (channels, height, _) = value, value[1][1:]
        zero, share = torch.zeros(1, dtype=torch.float64), torch.full((1, 1, *kernel), 1.0 / math.prod(kernel),
                                                                      dtype=torch.float64)
        if pad == (0, 0) and kernel[0] == stride[0] and height % kernel[0] == 0:
            # No window crosses the border between two channels when they stand below each other in one image.
            tall, _ = self.add("view", [number], (1, 1, channels * height, full[3]))
            means, _ = self.add("conv", [tall], (1, 1, channels * after[2], after[3]), W=share, b=zero, size=zero,
                                stride=stride)
            return self.add("view", [means], after)
        if channels * channels * math.prod(kernel) > _MOST_ENTRIES:
            raise UnsupportedError("means over windows of too many channels")
        W = torch.eye(channels, dtype=torch.float64)[:, :, None, None] * share
        return self.add("conv", [number], after, W=W, b=zero.expand(channels), size=zero.expand(channels),
                        stride=stride, pad=pad)

    def arithmetic(self, step, node: fx.Node, after) -> Value:
        first, second = node.args
        if first in self.of and second in self.of:
            if step not in (torch.add, torch.sub):
                raise UnsupportedError("a product or a quotient of two values")
            x, y = self.of[first], self.of[second]
            if x[1] != y[1]:
                raise UnsupportedError("a sum of values with different shapes")
            return self.add("add", [x[0], (y if step is torch.add else self.scaled(y, -1.0, 0.0))[0]], after)
        x, c = (self.of[first], self.constant(second)) if first in self.of else (self.of[second], self.constant(first))
        if math.prod(after) != math.prod(x[1]):
            raise UnsupportedError("a number that makes the value larger")
        x = x if x[1] == after else self.add("view", [x[0]], after)
        if step is torch.add:
            return self.scaled(x, 1.0, c)
        if step is torch.sub:
            return self.scaled(x, 1.0, -c) if first in self.of else self.scaled(x, -1.0, c)
        if step is torch.mul:
            return self.scaled(x, c, 0.0)
        if step is _onnx_div and first in self.of and bool((c != 0).all()):
            return self.scaled(x, 1.0 / c, 0.0, exact=False)
        raise UnsupportedError(f"the operation {getattr(step, '__name__', step)!r}")

    def move(self, module, node: fx.Node) -> Value:
        """A module or a call that only moves entries is applied to their numbers."""
        source = node.args[0]
        if source not in self.of or any(a in self.of for a in node.all_input_nodes if a is not source):
            raise UnsupportedError("positions that depend on the input")
        number, full = self.of[source]
        others, options = fx.map_arg((node.args[1:], node.kwargs), self.known.__getitem__)
        count = math.prod(full)
        numbers = torch.arange(count, dtype=torch.float64)
        # A mean of numbers can be a number too, so other values are moved as well.
        values = torch.randn(count, dtype=torch.float64, generator=torch.Generator().manual_seed(0))
        at, moved = (module(x.reshape(full), *others, **options) for x in (numbers, values))
        if not isinstance(at, torch.Tensor):
            raise UnsupportedError(f"{node.name!r} gives several values")
        after, at = tuple(at.shape), at.reshape(-1)
        whole = at.round().long()
        if not at.numel() or bool((whole != at).any()) or int(whole.min()) < 0 or int(whole.max()) >= count or \
                not torch.equal(values[whole], moved.reshape(-1)):
            raise UnsupportedError(f"{node.name!r} calculates")
        if torch.equal(at, numbers):
            return (number, full) if after == full else self.add("view", [number], after)
        return self.add("pick", [number], after, at=whole + 1)


def image_layers(model: nn.Module, input_shape) -> ConvNet:
    """The layers of a network for `n2v.nn.forward_bounds.ForwardSearch`, on the processor.

    Args:
        model: A graph as `load_onnx` or `trace_model` returns it, in eval mode and on the processor. Not changed.
        input_shape: The shape of the input tensor, with its batch axis.

    Raises:
        UnsupportedError: A part of the network is no such layer.
    """
    if not isinstance(model, fx.GraphModule):
        raise UnsupportedError("a network without a graph")
    given, model = model, constants_as_layers(model)
    nodes = list(model.graph.nodes)
    inputs = [node for node in nodes if node.op == "placeholder"]
    if len(inputs) != 1:
        raise UnsupportedError("several inputs")
    kinds = {p.dtype for p in model.state_dict().values() if p.is_floating_point()}
    zeros = torch.zeros(tuple(input_shape), dtype=kinds.pop() if len(kinds) == 1 else torch.float32)
    watch, run = MemoryWatch(given), _Values(model)
    with torch.no_grad():
        try:
            watch.run(zeros)
            run.run(zeros.clone())
        except (RuntimeError, TypeError, ValueError, IndexError, NotImplementedError) as error:
            raise UnsupportedError(f"{type(error).__name__}: {error}") from error
        if watch.overwrote is not None:
            writer, value = watch.overwrote
            raise UnsupportedError(f"{writer.name!r} changes the value of {value.name!r} in place")
        reader = _Reader(model, run.of, inputs[0])
        for node in nodes:
            if node.op == "output":
                if not isinstance(node.args[0], fx.Node) or node.args[0] not in reader.of:
                    raise UnsupportedError("the output is constant, or there are several")
                number, full = reader.of[node.args[0]]
                if len(reader.shapes[number]) != 1 or number != len(reader.shapes) - 1 or not reader.layers:
                    reader.add("view", [number], (1, math.prod(full)))
            elif any(source in reader.of for source in node.all_input_nodes):
                reader.read(node)
    return ConvNet(reader.layers, reader.shapes)
