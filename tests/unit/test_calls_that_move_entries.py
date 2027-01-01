"""Calls of a PyTorch model that only move entries: `transpose`, an index, `split` and `chunk`.

Every network here is affine, so the exact range of each output over a box follows from its matrix. The set of
every method must have that range: a wrong axis or a wrong entry gives another one.
"""

import numpy as np
import pytest
import torch
import torch.nn as nn

import n2v
from n2v.sets import Box, ImageStar, ImageZono, ImplicitStar, Star, Zono

T, E = 3, 4


class _Call(nn.Module):
    def __init__(self, call, features=E):
        super().__init__()
        self.call, self.layer = call, nn.Linear(features, features)

    def forward(self, x):
        return self.call(self.layer(x))


MOVES = {
    "transpose": lambda x: x.transpose(1, 2),
    "transpose from the end": lambda x: x.transpose(-1, -2),
    "transpose as a function": lambda x: torch.transpose(x, -2, -1),
    "transpose by name": lambda x: x.transpose(dim0=2, dim1=1),
    "swapaxes": lambda x: torch.swapaxes(x, 1, -1),
    "the same axis twice": lambda x: x.transpose(1, -2),
    "heads": lambda x: x.view(1, T, 2, 2).transpose(1, 2).transpose(-2, -1),
    "slice": lambda x: x[:, 1:],
    "slices with steps": lambda x: x[:, ::2, 1:-1],
    "slice from the end": lambda x: x[..., -2:],
    "one token": lambda x: x[:, 0],
    "the last token": lambda x: x[:, -1, :],
    "one entry of every token": lambda x: x[..., 1],
    "one entry": lambda x: x[:, 2, 3:],
    "a new axis": lambda x: x[:, None, :, 2],
    "without the first axis": lambda x: x[0, 1:, ::3],
    "split into sizes": lambda x: _joined(*(x.split([1, 3], -1)[i] for i in (0, 1))),
    "parts with names": lambda x: _named(x),
    "split by a size": lambda x: x.split(2, 1)[1],
    "split as a function": lambda x: torch.split(x, 3, dim=2)[0],
    "split on the first axis": lambda x: x.split(1)[0],
    "chunk": lambda x: x.chunk(2, dim=-1)[1],
    "chunk with a smaller end": lambda x: torch.chunk(x, 2, 1)[1],
    "fewer chunks than asked for": lambda x: x.chunk(2, 1)[-1],
}


def _joined(first, second):
    return torch.cat([2 * second, first], -1)


def _named(x):
    first, second, third = x.split(1, dim=1)
    return first - 2 * third + second


SETS = {
    "star": lambda lb, ub: Star.from_bounds(lb, ub),
    "zono": lambda lb, ub: Zono.from_bounds(lb, ub),
    "backward": lambda lb, ub: ImplicitStar.from_box(lb, ub),
}


def _box(shape=(1, T, E)):
    rng = np.random.default_rng(3)
    center, radius = rng.normal(size=shape), rng.uniform(0.1, 1.0, size=shape)
    return center, radius


def _exact_range(net, center, radius):
    x = torch.tensor(center)
    matrix = torch.autograd.functional.jacobian(net, x).reshape(-1, x.numel()).numpy()
    middle, reach = net(x).detach().numpy().reshape(-1), np.abs(matrix) @ radius.reshape(-1)
    return middle - reach, middle + reach


@pytest.mark.parametrize("kind", SETS)
@pytest.mark.parametrize("name", MOVES)
def test_the_set_has_the_range_of_the_network(name, kind):
    torch.manual_seed(1)
    net = _Call(MOVES[name]).double().eval()
    center, radius = _box()
    model = n2v.NeuralNetwork(net, input_size=(T, E))
    out, = model.reach(SETS[kind]((center - radius).reshape(-1), (center + radius).reshape(-1)), "approx")
    lower, upper = (np.asarray(b).reshape(-1) for b in out.bounds())
    least, largest = _exact_range(net, center, radius)
    np.testing.assert_allclose(lower, least, atol=1e-6)
    np.testing.assert_allclose(upper, largest, atol=1e-6)
    assert (lower <= least + 1e-12).all() and (upper >= largest - 1e-12).all()


@pytest.mark.parametrize("name", MOVES)
def test_a_box_holds_the_range_and_check_support_names_the_rules(name):
    torch.manual_seed(1)
    net = _Call(MOVES[name]).double().eval()
    center, radius = _box()
    model = n2v.NeuralNetwork(net, input_size=(T, E))
    out, = model.reach(Box((center - radius).reshape(-1), (center + radius).reshape(-1)), "approx")
    lower, upper = (np.asarray(b).reshape(-1) for b in out.bounds())
    least, largest = _exact_range(net, center, radius)
    assert (lower <= least + 1e-9).all() and (upper >= largest - 1e-9).all()
    assert n2v.check_support(net).supported


REFUSED = {
    "an index computed from the input": lambda x: x[:, x[0, :, 0].argmax()],
    "a mask": lambda x: x[x > 0],
    "a list of positions": lambda x: x[:, [0, 2]],
    "an index without a comma": lambda x: x[0],
    "a length from the shape": lambda x: x[:, :x.shape[1] - 1],
    "an axis from the shape": lambda x: x.transpose(1, x.dim() - 1),
    "true as an index": lambda x: x[:, True],
    "a write through an index": lambda x: _write(x),
}


def _write(x):
    x[:, 0] = 0
    return x


@pytest.mark.parametrize("name", REFUSED)
def test_another_index_is_refused_or_right(name):
    """What the layers do not know is refused, never read as something else."""
    torch.manual_seed(1)
    net = _Call(REFUSED[name]).double().eval()
    center, radius = _box()
    with pytest.raises((NotImplementedError, ValueError, TypeError, torch.fx.proxy.TraceError)):
        n2v.NeuralNetwork(net, input_size=(T, E)).reach(
            Star.from_bounds((center - radius).reshape(-1), (center + radius).reshape(-1)), "approx")


IMAGE = {
    "rows": (lambda x: x[:, :, 1:], True),
    "channels": (lambda x: x[:, 1:2], True),
    "turned": (lambda x: x.transpose(2, 3), True),
    "channels first and last": (lambda x: x.transpose(1, -1), True),
    "halves": (lambda x: x.chunk(2, 1)[1], True),
    "one channel without its axis": (lambda x: x[:, 0], False),
    "the first two axes": (lambda x: x.transpose(0, 1), False),
}


@pytest.mark.parametrize("name", IMAGE)
def test_an_image_stays_an_image_or_is_refused(name):
    call, answered = IMAGE[name]
    torch.manual_seed(2)
    net = nn.Sequential(nn.Conv2d(2, 2, 1), _Call(call, features=3)).double().eval()
    center, radius = _box((1, 2, 4, 3))
    net[1].layer = nn.Identity()
    first = ImageStar.from_bounds((center - radius)[0].transpose(1, 2, 0), (center + radius)[0].transpose(1, 2, 0))
    if not answered:
        with pytest.raises(NotImplementedError):
            n2v.NeuralNetwork(net, input_size=(2, 4, 3)).reach(first, "approx")
        return
    out, = n2v.NeuralNetwork(net, input_size=(2, 4, 3)).reach(first, "approx")
    assert isinstance(out, ImageStar)
    shape = net(torch.tensor(center)).shape
    least, largest = (b.reshape(shape)[0].transpose(1, 2, 0) for b in _exact_range(net, center, radius))
    lower, upper = out.bounds()
    np.testing.assert_allclose(np.asarray(lower).reshape(least.shape), least, atol=1e-6)
    np.testing.assert_allclose(np.asarray(upper).reshape(least.shape), largest, atol=1e-6)


def _writes_through_a_view(x):
    part = x[:, 0]
    part += 1
    return x


def _writes_through_a_turned_view(x):
    turned = x.transpose(1, 2)
    turned *= 2
    return turned.reshape(1, T * E) + x.reshape(1, T * E)


def _writes_into_a_part(x):
    first, second = x.split([1, 2], 1)
    second -= first
    return x


@pytest.mark.parametrize("call", [_writes_through_a_view, _writes_through_a_turned_view, _writes_into_a_part])
def test_a_write_into_a_view_that_is_read_later_is_refused(call):
    """The results of these calls are views: a write into one changes the tensor that it was taken from."""
    torch.manual_seed(1)
    net = _Call(call).double().eval()
    center, radius = _box()
    with pytest.raises(NotImplementedError, match="in place"):
        n2v.NeuralNetwork(net, input_size=(T, E)).reach(
            Star.from_bounds((center - radius).reshape(-1), (center + radius).reshape(-1)), "approx")


@pytest.mark.parametrize("name", MOVES)
def test_exact_reachability_answers_them(name):
    torch.manual_seed(1)
    net = _Call(lambda x: torch.relu(MOVES[name](x))).double().eval()
    center, radius = _box()
    radius = 0.2 * radius
    pieces = n2v.NeuralNetwork(net, input_size=(T, E)).reach(
        Star.from_bounds((center - radius).reshape(-1), (center + radius).reshape(-1)), "exact")
    lower = np.min([np.asarray(s.bounds()[0]).reshape(-1) for s in pieces], axis=0)
    upper = np.max([np.asarray(s.bounds()[1]).reshape(-1) for s in pieces], axis=0)
    least, largest = _exact_range(_affine(net, name), center, radius)
    np.testing.assert_allclose(lower, np.maximum(least, 0), atol=1e-6)
    np.testing.assert_allclose(upper, np.maximum(largest, 0), atol=1e-6)


def _affine(net, name):
    """The same network without its ReLUs."""
    other = _Call(MOVES[name]).double().eval()
    other.load_state_dict(net.state_dict())
    return other


class _Block(nn.Module):
    """A guard with one block as people write it in PyTorch: heads by view and transpose, one matrix for query, key
    and value cut by chunk, the verdict read at the first token."""

    def __init__(self, plain):
        super().__init__()
        self.plain, self.qkv, self.out = plain, nn.Linear(E, 3 * E), nn.Linear(E, E)
        self.norm, self.up, self.down, self.head = nn.LayerNorm(E), nn.Linear(E, 6), nn.Linear(6, E), nn.Linear(E, 2)

    def forward(self, x):
        if self.plain:
            q, k, v = self.qkv(self.norm(x)).chunk(3, dim=-1)
            q, k, v = (a.view(1, T, 2, 2).transpose(1, 2) for a in (q, k, v))
            a = torch.softmax(q @ k.transpose(-2, -1) * 0.5, -1) @ v
            x = x + self.out(a.transpose(1, 2).reshape(1, T, E))
            return self.head((x + self.down(torch.relu(self.up(x))))[:, 0])
        y, eye = self.qkv(self.norm(x)), torch.eye(3 * E, dtype=torch.float64)
        q, k, v = (torch.matmul(y, eye[:, i * E:(i + 1) * E]).view(1, T, 2, 2).permute(0, 2, 1, 3) for i in range(3))
        a = torch.softmax(q @ k.permute(0, 1, 3, 2) * 0.5, -1) @ v
        x = x + self.out(a.permute(0, 2, 1, 3).reshape(1, T, E))
        x = x + self.down(torch.relu(self.up(x)))
        return self.head(x.view(1, T * E) @ torch.eye(T * E, E, dtype=torch.float64))


@pytest.mark.parametrize("kind", SETS)
def test_an_attention_block_in_plain_pytorch(kind):
    """The block has the bounds of the same block in the calls that n2v already knew, and they hold its values."""
    torch.manual_seed(4)
    plain, known = _Block(True).double().eval(), _Block(False).double().eval()
    known.load_state_dict(plain.state_dict())
    center, radius = _box()
    radius = 0.02 * radius
    found = []
    for net in (plain, known):
        out, = n2v.NeuralNetwork(net, input_size=(T, E)).reach(
            SETS[kind]((center - radius).reshape(-1), (center + radius).reshape(-1)), "approx")
        found.append([np.asarray(b).reshape(-1) for b in out.bounds()])
    np.testing.assert_allclose(found[0], found[1], atol=1e-7)
    x = torch.tensor(center + radius * np.random.default_rng(0).uniform(-1, 1, size=(500, T, E)))
    y = torch.cat([plain(row[None]) for row in x]).detach().numpy()
    assert (y >= found[0][0] - 1e-9).all() and (y <= found[0][1] + 1e-9).all()


THREE_AXES = {
    "transpose": lambda x: x.transpose(1, 2),
    "slice": lambda x: x[:, :, 1:],
    "the first token": lambda x: x[:, 0:1],
    "split into sizes": lambda x: x.split([1, 1], 1)[0],
    "chunk": lambda x: x.chunk(2, 1)[1],
    "concatenation": lambda x: torch.cat([x, 2 * x], 2),
}


@pytest.mark.parametrize("name", THREE_AXES)
@pytest.mark.parametrize("kind", [ImageStar, ImageZono])
def test_an_image_set_does_not_stand_for_a_tensor_of_three_axes(kind, name):
    """The entries of an image set are those of a (1, C, H, W) tensor. Read so, the axes of a (1, 2, 3) tensor are
    others: `transpose(1, 2)` would leave every entry in its place, and a false proof would follow."""
    class Net(nn.Module):
        def forward(self, x):
            return THREE_AXES[name](x)

    image = np.arange(6.0).reshape(2, 3, 1)
    net = n2v.NeuralNetwork(Net().double(), input_size=(2, 3))
    with pytest.raises(NotImplementedError, match=r"\(1, C, H, W\)"):
        net.reach(kind.from_bounds(image, image), "approx")
    flat, = net.reach(Star.from_bounds(np.arange(6.0), np.arange(6.0)), "approx")
    y = Net()(torch.arange(6.0, dtype=torch.float64).reshape(1, 2, 3)).reshape(-1).numpy()
    np.testing.assert_allclose(np.ravel(flat.bounds()[0]), y, atol=1e-9)


@pytest.mark.parametrize("operator", ["Concat", "Slice", "Split", "Transpose"])
@pytest.mark.parametrize("kind", [ImageStar, ImageZono])
def test_an_image_set_does_not_stand_for_an_onnx_tensor_of_three_axes(kind, operator, tmp_path):
    import onnx
    from onnx import TensorProto, helper, numpy_helper
    ints = lambda n, *v: numpy_helper.from_array(np.array(v, np.int64), n)  # noqa: E731
    node, given, out = {
        "Concat": (dict(inputs=["x", "x"], outputs=["y"], axis=2), [], (1, 2, 6)),
        "Slice": (dict(inputs=["x", "a", "b", "c"], outputs=["y"]), [ints("a", 1), ints("b", 3), ints("c", 2)],
                  (1, 2, 2)),
        "Split": (dict(inputs=["x", "s"], outputs=["y", "z"], axis=1), [ints("s", 1, 1)], (1, 1, 3)),
        "Transpose": (dict(inputs=["x"], outputs=["y"], perm=[0, 2, 1]), [], (1, 3, 2))}[operator]
    real = TensorProto.FLOAT
    graph = helper.make_graph([helper.make_node(operator, **node)], "g",
                              [helper.make_tensor_value_info("x", real, (1, 2, 3))],
                              [helper.make_tensor_value_info("y", real, out)], given)
    onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)], ir_version=8),
              tmp_path / "m.onnx")
    net = n2v.NeuralNetwork(n2v.utils.load_onnx(str(tmp_path / "m.onnx")), input_size=(2, 3))
    image = np.arange(6.0).reshape(2, 3, 1)
    with pytest.raises(NotImplementedError):
        net.reach(kind.from_bounds(image, image), "approx")
