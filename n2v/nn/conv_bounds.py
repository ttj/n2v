"""Proofs for ReLU networks with convolutions and residual sums on the CPU or the graphics card."""
from __future__ import annotations

import time
from dataclasses import dataclass, field, replace
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from n2v.nn.split_search import improve, split_search
from n2v.nn.vit_bounds import Bounds as _ViTBounds
from n2v.nn.vit_crown import _require_same_outputs

relu_lines = _ViTBounds.relu_lines


@dataclass
class Op:
    """One layer: value ``out`` from the values ``inputs``. ``size`` holds the absolute values behind b."""
    kind: str                                   # conv, linear, relu, add, flat
    out: int
    inputs: Tuple[int, ...]
    W: Optional[torch.Tensor] = None            # conv [out, in, k, k], linear [out, in]
    b: Optional[torch.Tensor] = None
    size: Optional[torch.Tensor] = None
    stride: Tuple[int, int] = (1, 1)
    pad: Tuple[int, int] = (0, 0)


class ConvNet:
    """The layers of a network in order. Value 0 is the input and the last value the output."""

    def __init__(self, ops, shapes):
        self.ops, self.shapes = ops, shapes     # shapes without the batch dimension
        self.device, self.dtype = torch.device("cpu"), torch.float64

    def to(self, device, dtype) -> ConvNet:
        def put(x):
            return None if x is None else x.to(device, dtype)
        net = ConvNet([Op(o.kind, o.out, o.inputs, put(o.W), put(o.b), put(o.size), o.stride, o.pad)
                       for o in self.ops], self.shapes)
        net.device, net.dtype = torch.device(device), dtype
        return net

    def map(self, op, x, W, plain=False):
        """The linear part of a layer with the weights ``W``."""
        if op.kind == "linear":
            return x @ W.T
        if not plain:
            return F.conv2d(x, W, stride=op.stride, padding=op.pad)
        columns = F.unfold(x, W.shape[2:], padding=op.pad, stride=op.stride)
        return (W.flatten(1) @ columns).reshape(len(x), *self.shapes[op.out])

    def back(self, op, g, plain=False):
        """The transposed linear part: coefficients of the inputs from those of the outputs."""
        if op.kind == "linear":
            return g @ op.W
        shape, k = self.shapes[op.inputs[0]], op.W.shape[2:]
        if plain:
            return F.fold(op.W.flatten(1).T @ g.flatten(2), shape[1:], k, padding=op.pad, stride=op.stride)
        unread = [n - ((m - 1) * s - 2 * p + w)
                  for n, m, s, p, w in zip(shape[1:], g.shape[2:], op.stride, op.pad, k)]
        return F.conv_transpose2d(g, op.W, stride=op.stride, padding=op.pad, output_padding=unread)

    def forward(self, x) -> Dict[int, torch.Tensor]:
        """All values for inputs [B, *shape]."""
        v = {0: x}
        for op in self.ops:
            a = v[op.inputs[0]]
            if op.kind in ("conv", "linear"):
                b = op.b.reshape(-1, *[1] * (len(self.shapes[op.out]) - 1))
                v[op.out] = self.map(op, a, op.W) + b
            elif op.kind == "relu":
                v[op.out] = a.clamp_min(0)
            elif op.kind == "add":
                v[op.out] = a + v[op.inputs[1]]
            else:
                v[op.out] = a.flatten(1)
        return v


def load_conv_onnx(path) -> ConvNet:
    """The network of an ONNX file, with each BatchNormalization multiplied into the layer before it.

    Raises:
        NotImplementedError: A layer is not covered, or the file computes something else than the result.
    """
    import onnx
    from onnx import numpy_helper
    graph = onnx.load(str(path)).graph
    const = {i.name: numpy_helper.to_array(i) for i in graph.initializer}
    source = [i for i in graph.input if i.name not in const]
    if len(source) != 1 or len(graph.output) != 1:
        raise NotImplementedError("only networks with one input and one output are covered")
    dims = [d.dim_value for d in source[0].type.tensor_type.shape.dim]
    value, shapes, ops = {source[0].name: 0}, [tuple(dims[1:])], []
    readers = [name for node in graph.node for name in node.input] + [graph.output[0].name]

    def real(name):
        return torch.from_numpy(np.array(const[name], dtype=np.float64))

    def refuse(node, why):
        raise NotImplementedError(f"{node.op_type} {node.name or node.output[0]}: {why}")

    def add(node, kind, names, shape, **more):
        shapes.append(tuple(shape))
        ops.append(Op(kind, len(shapes) - 1, tuple(value[n] for n in names), **more))
        value[node.output[0]] = len(shapes) - 1

    for node in graph.node:
        at = {a.name: onnx.helper.get_attribute_value(a) for a in node.attribute}
        kind, inputs = node.op_type, list(node.input)
        if kind == "Constant":
            if "value" not in at:
                refuse(node, "no tensor")
            const[node.output[0]] = numpy_helper.to_array(at["value"])
            continue
        if inputs[0] not in value:
            refuse(node, "its first input is no value of the network")
        shape = shapes[value[inputs[0]]]
        if kind != "Add" and any(n and n not in const for n in inputs[1:]):
            refuse(node, "a weight is no constant")
        if kind == "Conv":
            W, pads = real(inputs[1]), at.get("pads", [0, 0, 0, 0])
            if (len(shape) != 3 or at.get("group", 1) != 1 or any(d != 1 for d in at.get("dilations", [1]))
                    or pads[:2] != pads[2:] or at.get("auto_pad", b"NOTSET") != b"NOTSET"):
                refuse(node, "groups, dilations, uneven padding and other than two dimensions are not covered")
            b = real(inputs[2]) if len(inputs) > 2 and inputs[2] else torch.zeros(len(W), dtype=torch.float64)
            stride, pad = tuple(at.get("strides", [1, 1])), tuple(pads[:2])
            size = [(n + 2 * p - k) // s + 1 for n, p, k, s in zip(shape[1:], pad, W.shape[2:], stride)]
            add(node, "conv", inputs[:1], (len(W), *size), W=W, b=b, size=b.abs(), stride=stride, pad=pad)
        elif kind == "BatchNormalization":
            op = ops[-1]
            if (op.out != value[inputs[0]] or op.kind not in ("conv", "linear") or readers.count(inputs[0]) != 1
                    or at.get("training_mode", 0)):
                refuse(node, "it does not follow a linear layer")
            scale, shift, mean, var = map(real, inputs[1:5])
            scale = scale / torch.sqrt(var + at.get("epsilon", 1e-5))
            op.W = op.W * scale.reshape(-1, *[1] * (op.W.dim() - 1))
            op.b, op.size = (op.b - mean) * scale + shift, (op.size + mean.abs()) * scale.abs() + shift.abs()
            value[node.output[0]] = op.out
        elif kind == "Gemm":
            if len(shape) != 1 or at.get("transA", 0):
                refuse(node, "the input is no vector")
            W = real(inputs[1]) * at.get("alpha", 1.0)
            W = W if at.get("transB", 0) else W.T
            b = torch.zeros(len(W), dtype=torch.float64)
            if len(inputs) > 2 and inputs[2]:
                b = b + real(inputs[2]).reshape(-1) * at.get("beta", 1.0)
            add(node, "linear", inputs[:1], (len(W),), W=W, b=b, size=b.abs())
        elif kind == "Relu":
            add(node, "relu", inputs, shape)
        elif kind == "Flatten" and at.get("axis", 1) == 1:
            add(node, "flat", inputs, (int(np.prod(shape)),))
        elif kind == "Add" and inputs[1] in value and shapes[value[inputs[1]]] == shape:
            add(node, "add", inputs, shape)
        else:
            refuse(node, "not covered")
    if value[graph.output[0].name] != len(shapes) - 1:
        raise NotImplementedError("the output of the network is not its last layer")
    net = ConvNet(ops, shapes)
    _require_same_outputs(lambda x: net.forward(x)[len(shapes) - 1], net.shapes[0], path)
    return net


@dataclass
class State:
    """What is known about the values of a network over one input box.

    The ReLUs whose sign is open are numbered through all layers: ``read[k]`` holds their places in layer k,
    ``span[k]`` their numbers, ``lines`` their bounds [1, U], or [S, U] for rows that have a part each.
    """
    lo: Dict[int, torch.Tensor]                 # [1, *shape] per value
    up: Dict[int, torch.Tensor]
    size: Dict[int, torch.Tensor]               # the absolute values behind each value, for the rounding terms
    on: Dict[int, torch.Tensor] = field(default_factory=dict)       # 1 for the ReLUs with an input >= 0
    read: Dict[int, torch.Tensor] = field(default_factory=dict)
    span: Dict[int, Tuple[int, int]] = field(default_factory=dict)
    lines: Optional[Tuple[torch.Tensor, torch.Tensor]] = None
    split: Optional[torch.Tensor] = None        # [S, U]: 1 for h >= 0, -1 for h <= 0, 0 without a split

    def to(self, dtype) -> State:
        def put(d):
            return {k: x.to(dtype) for k, x in d.items()}
        return State(put(self.lo), put(self.up), put(self.size), put(self.on), self.read, self.span,
                     tuple(x.to(dtype) for x in self.lines))

    def parts(self, split) -> State:
        """The same box for rows that have a part each. An empty part may get any bound."""
        lo, up = self.lines
        lo = torch.where(split > 0, lo.clamp_min(0), lo)
        up = torch.where(split < 0, up.clamp_max(0), up)
        return replace(self, lines=(lo, torch.maximum(lo, up)), split=split.to(lo.dtype))


class Bounds:
    """The passes through a network. With ``sure`` their results hold in spite of the rounding."""

    def __init__(self, net: ConvNet, sure: bool = False):
        if sure and net.dtype != torch.float64:
            raise ValueError("a sure bound needs 64-bit numbers")
        self.net, self.sure = net, sure
        self.watch = None                       # a list receives the coefficients of the open ReLUs, for the splits
        entries = max(int(np.prod(s)) for s in net.shapes)
        fans = max(max(op.W[0].numel(), op.W[:, 0].numel()) for op in net.ops if op.W is not None)
        self.K = 8 * (entries + fans + len(net.ops) + 200) * torch.finfo(torch.float64).eps / 2 if sure else 0.0

    def _cost(self, g, size):
        """What an error of K size in y costs in g y."""
        return self.K * (g.abs() * size).flatten(1).sum(1) if self.sure else 0.0

    # ---- forward: intervals ----

    def start(self, lb, ub) -> State:
        """The state for the input box [1, *shape]."""
        empty = torch.zeros(1, 0, dtype=self.net.dtype, device=self.net.device)
        return State({0: lb}, {0: ub}, {0: torch.maximum(lb.abs(), ub.abs())}, lines=(empty, empty))

    def push(self, st, op):
        """Interval bounds of the value of ``op`` from those of its inputs."""
        x, net, sure = op.inputs[0], self.net, self.sure
        lo, up, size = st.lo[x], st.up[x], st.size[x]
        if op.kind in ("conv", "linear"):
            mid, rad, W = (lo + up) / 2, (up - lo) / 2, op.W.abs()
            b, behind = (z.reshape(-1, *[1] * (lo.dim() - 2)) for z in (op.b, op.size))
            size = 1.01 * (net.map(op, torch.maximum(lo.abs(), up.abs()), W, sure) + behind)
            mid, rad = net.map(op, mid, op.W, sure) + b, net.map(op, rad, W, sure) + self.K * size
            lo, up = mid - rad, mid + rad
            if sure:                            # the last two sums
                lo, up = lo - self.K * size, up + self.K * size
        elif op.kind == "relu":
            lo, up, size = lo.clamp_min(0), up.clamp_min(0), up.clamp_min(0)
        elif op.kind == "add":
            y = op.inputs[1]
            size = 1.01 * (torch.maximum(lo.abs(), up.abs()) + torch.maximum(st.lo[y].abs(), st.up[y].abs()))
            lo, up = lo + st.lo[y] - self.K * size, up + st.up[y] + self.K * size
        else:
            lo, up, size = (z.flatten(1) for z in (lo, up, size))
        st.lo[op.out], st.up[op.out], st.size[op.out] = lo, up, size

    def settle(self, st, op):
        """Number the ReLUs of the layer ``op`` whose sign is open, from the bounds of its input."""
        x, (lo, up) = op.inputs[0], st.lines
        low, high = st.lo[x].flatten(1), st.up[x].flatten(1)
        on = low >= 0
        st.on[op.out] = on.to(low.dtype)
        st.read[op.out] = (~on & ~(high <= 0))[0].nonzero().flatten()        # a NaN stays open
        st.span[op.out] = lo.shape[1], lo.shape[1] + len(st.read[op.out])
        st.lines = tuple(torch.cat([old, new[:, st.read[op.out]]], 1) for old, new in ((lo, low), (up, high)))

    # ---- backward: linear functions ----

    def low(self, st, value, L, slopes=None, beta=None):
        """Lower bounds [S] of L y over the box, for y = ``value`` and L [S, *shape].

        ``slopes`` [S, U] in [0, 1] are those of the lines under the open ReLUs, ``beta`` [S, U] >= 0 the
        multipliers of the splits. Both may have more columns than this pass needs.
        """
        net, held, c, err = self.net, {value: L}, 0.0, 0.0

        def hold(y, g):
            nonlocal err
            if y in held:
                g = held[y] + g
                err = err + self._cost(g, torch.maximum(st.lo[y].abs(), st.up[y].abs()))
            held[y] = g

        for op in reversed(net.ops):
            g = held.pop(op.out, None)
            if g is None:
                continue
            x = op.inputs[0]
            if op.kind in ("conv", "linear"):
                c = c + (g * op.b.reshape(-1, *[1] * (g.dim() - 2))).flatten(1).sum(1)
                err = err + self._cost(g, st.size[op.out])
                hold(x, net.back(op, g, self.sure))
            elif op.kind == "relu":
                g, c1, e1 = self._relu(st, op, g.flatten(1), slopes, beta)
                c, err = c + c1, err + e1
                hold(x, g.reshape(-1, *net.shapes[x]))
            elif op.kind == "add":
                hold(x, g), hold(op.inputs[1], g)
            else:
                hold(x, g.reshape(-1, *net.shapes[x]))
        g = held[0].flatten(1)
        lb, ub = st.lo[0].flatten(1), st.up[0].flatten(1)
        total = c + (g.clamp_min(0) * lb + g.clamp_max(0) * ub).sum(1)
        if not self.sure:
            return total
        err = err + self._cost(g, torch.maximum(lb.abs(), ub.abs())) + self.K * total.abs()
        return total - 1.01 * err - 1e-100                    # the last number covers underflow

    def _relu(self, st, op, R, slopes, beta):
        """From the outputs of a ReLU layer to its inputs: coefficients, constant, rounding cost."""
        (i, j), at = st.span[op.out], st.read[op.out]
        G = R * st.on[op.out]
        if i == j:
            return G, 0.0, 0.0
        r, (lo, up) = R[:, at], (z[:, i:j] for z in st.lines)
        if self.watch is not None:
            self.watch.append(r)
        low, s, t = relu_lines(lo, up, None if slopes is None else slopes[:, i:j])
        pos, neg = r.clamp_min(0), r.clamp_max(0)
        g, c, err = pos * low + neg * s, (neg * t).sum(1), 0.0
        m = st.size[op.inputs[0]].flatten(1)[:, at] if self.sure else None
        if self.sure:
            err = self._cost(r, m) + self.K * (neg.abs() * t).sum(1)
        if beta is not None:                    # split * h >= 0 in the part, so this only lowers the function
            g = g - beta[:, i:j] * st.split[:, i:j]
            err = err + self._cost(beta[:, i:j], m)
        return G.index_copy(1, at, g), c, err


class Search:
    """Proofs that every output y over a box has G y > g in all rows. ``net`` comes from ``load_conv_onnx``."""

    def __init__(self, net, device="cpu", fast=torch.float32, log=None, memory=2 ** 30):
        self.f, self.x = Bounds(net.to(device, fast)), Bounds(net.to(device, torch.float64), sure=True)
        self.log, self.parts = log or (lambda *_: None), 0
        self.closed = None                      # a list receives (rows, signs) of the parts that were proved
        widest = max(int(np.prod(s)) for s in net.shapes)
        columns = max(op.W[0].numel() * int(np.prod(net.shapes[op.out][1:])) for op in net.ops if op.W is not None)
        self.fast_rows, self.sure_rows = (max(1, min(4096, memory // z)) for z in (16 * widest, 16 * columns))

    def prove(self, lb, ub, G, g, seconds=float("inf"), steps=20, **how) -> bool:
        """True only when each row is proved by 64-bit bounds with their rounding terms. False means nothing.

        ``seconds`` limits the search, ``steps`` is the number of ascent steps for the bounds of the layers,
        ``how`` goes to ``split_search``.
        """
        end, net, self.parts = time.monotonic() + seconds, self.x.net, 0
        G, g = np.atleast_2d(np.asarray(G, dtype=np.float64)), np.asarray(g, dtype=np.float64).reshape(-1)
        real = dict(dtype=torch.float64, device=net.device)
        lb, ub = (torch.tensor(np.asarray(a, dtype=np.float64), **real).reshape(1, *net.shapes[0]) for a in (lb, ub))
        self.G, self.g = torch.tensor(G, **real), torch.tensor(g, **real)
        self.root = self.layers(lb, ub, steps)
        self.quick = self.root.to(self.f.net.dtype)
        rows, U = torch.arange(len(g), device=net.device), self.root.lines[0].shape[1]
        none = torch.zeros(len(g), U, dtype=torch.int8, device=net.device)
        first = self._first(self.quick, len(g))
        self.log("open ReLUs", [j - i for i, j in self.root.span.values()])
        a, b, v = improve(lambda *z: self.value(rows, *z), none, first, torch.zeros_like(first), 40)
        with torch.no_grad():
            left = ~(self.sure(rows, none, a, b) > 0)
        self.keep(rows[~left], none[~left])
        self.log("open rows", int(left.sum()), "worst", float(v.min()))
        self.G, self.g = self.G[left], self.g[left]
        return split_search(self, a[left], end, log=self.log, **how)

    @staticmethod
    def _first(st, rows):
        lo, up = st.lines
        return (up > -lo).to(lo.dtype).repeat(rows, 1)

    def value(self, rows, s, a, b, bounds=None, state=None):
        """The margins of the parts ``s`` of ``rows``, by default with the 32-bit bounds."""
        bounds, state = bounds or self.f, state or self.quick
        G, g = (z[rows].to(bounds.net.dtype) for z in (self.G, self.g))
        return bounds.low(state.parts(s), len(bounds.net.shapes) - 1, G, a, b) - g

    def sure(self, rows, s, a, b):
        a, b = (z.detach().to(torch.float64) for z in (a, b))
        return self.value(rows, s, a.clamp(0, 1), b.clamp_min(0), self.x, self.root)

    def gains(self, rows, s, a, b):
        self.f.watch = []
        now = self.value(rows, s, a, b)
        r, self.f.watch = torch.cat(self.f.watch[::-1], 1), None
        lo, up = self.quick.parts(s).lines
        return now, torch.where((lo < 0) & (up > 0), -r.abs() * lo * up / (up - lo).clamp_min(1e-20), 0.0)

    def keep(self, rows, s):
        self.parts += len(rows)
        if self.closed is not None:
            self.closed.append((rows.cpu(), s.cpu()))

    def layers(self, lb, ub, steps) -> State:
        """The 64-bit bounds of all layers: intervals first, then a backward pass for each ReLU they leave open."""
        x = self.x
        with torch.no_grad():
            st = x.start(lb, ub)
        for op in x.net.ops:
            if op.kind == "relu":
                self._tighten(st, op.inputs[0], steps)
                x.settle(st, op)
            with torch.no_grad():
                x.push(st, op)
        return st

    def _tighten(self, st, y, steps):
        """Better bounds for the entries of the value ``y`` whose sign the intervals leave open."""
        f, x, shape = self.f, self.x, self.x.net.shapes[y]
        lo, up = (z[y].reshape(-1) for z in (st.lo, st.up))
        at = (~(lo >= 0) & ~(up <= 0)).nonzero().flatten()
        if not len(at) or all(op.kind != "relu" for op in x.net.ops[:y]):
            return
        quick = st.to(f.net.dtype)

        def rows(entry, side, bounds):
            L = torch.zeros(len(entry), lo.numel(), dtype=bounds.net.dtype, device=lo.device)
            L[torch.arange(len(entry), device=lo.device), entry] = side.to(L.dtype)
            return L.reshape(-1, *shape)

        entry, side = at.repeat(2), torch.tensor([1, -1], device=lo.device).repeat_interleave(len(at))
        found, slopes = [], []
        for z in torch.arange(len(entry), device=lo.device).split(self.fast_rows):
            a, L = self._first(quick, len(z)), rows(entry[z], side[z], f)
            a, _, v = improve(lambda s, a, b: f.low(quick, y, L, a), a, a, torch.zeros_like(a), steps, stop=0.0)
            found.append(v), slopes.append(a)
        found, slopes = torch.cat(found), torch.cat(slopes)
        # one side is enough for a decided sign
        need = ~(found.reshape(2, -1).flip(0) > 0).reshape(-1)
        entry, side, slopes = entry[need], side[need], slopes[need]
        with torch.no_grad():
            for z in torch.arange(len(entry), device=lo.device).split(self.sure_rows):
                v = x.low(st, y, rows(entry[z], side[z], x), slopes[z].to(torch.float64).clamp(0, 1))
                below = side[z] > 0
                lo[entry[z][below]] = torch.fmax(lo[entry[z][below]], v[below])
                up[entry[z][~below]] = torch.fmin(up[entry[z][~below]], -v[~below])
        st.lo[y], st.up[y] = (z.reshape(1, *shape) for z in (lo, up))
