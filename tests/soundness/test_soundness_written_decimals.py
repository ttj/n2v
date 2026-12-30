"""A counterexample satisfies the decimals of a VNN-LIB file as they are written.

A decimal such as 1.00000000000000001 is no float64 number, and the nearest one is 1. A comparison of an output with 1
accepts the output 1, which the file rejects. The oracle is the text itself, evaluated in fractions. An input that is
the nearest float64 number of a decimal of the file counts as that decimal where the file compares inputs alone, since
an input that the file fixes at 0.1 would have no value otherwise.
"""

from fractions import Fraction

import numpy as np
import pytest
import torch
import torch.nn as nn

import n2v
from n2v.specs import unsafe_groups
from n2v.utils.load_vnnlib import load_vnnlib
from n2v.utils.onnx_validate import check_witness
from n2v.utils.vnnlib2 import holds_as_written

_ABOVE_1 = "1.00000000000000001"       # its nearest float64 number is 1, below it
_BELOW_1 = "0.99999999999999999"       # its nearest float64 number is 1, above it


def _identity(size=1):
    net = nn.Sequential(nn.Linear(size, size, bias=False)).double()
    with torch.no_grad():
        net[0].weight.copy_(torch.eye(size))
    return net


def _file(tmp_path, asserts, inputs=1, outputs=1):
    names = [f"X_{i}" for i in range(inputs)] + [f"Y_{i}" for i in range(outputs)]
    path = tmp_path / "p.vnnlib"
    path.write_text("".join(f"(declare-const {name} Real)\n" for name in names)
                    + "".join(f"(assert {a})\n" for a in asserts))
    return str(path)


_BOX = ["(>= X_0 0)", "(<= X_0 1)"]


@pytest.mark.parametrize("asserts", [
    _BOX + [f"(>= Y_0 {_ABOVE_1})"],
    _BOX + [f"(<= {_ABOVE_1} Y_0)"],
    ["(>= X_0 1)", "(<= X_0 2)", f"(<= Y_0 {_BELOW_1})"],
    _BOX + [f"(= Y_0 {_ABOVE_1})"],
    _BOX + [f"(or (>= Y_0 {_ABOVE_1}) (>= Y_0 1.00000000000000002))"],
    [f"(or (and (>= X_0 0.0) (<= X_0 1.0) (>= Y_0 {_ABOVE_1})))"],
    _BOX + ["(>= (+ Y_0 Y_0) 2.00000000000000001)"],
    _BOX + [f"(>= (* Y_0 Y_0) {_ABOVE_1})"],
], ids=["at-least", "number-first", "at-most", "equal", "or", "table", "sum", "product"])
def test_no_counterexample_beyond_a_written_limit(tmp_path, asserts):
    """The identity misses each unsafe set by less than the distance of two float64 numbers, and an output on the
    nearest float64 number was a counterexample."""
    result = n2v.verify(_identity(), _file(tmp_path, asserts), timeout=20)
    assert result.verdict != "SAT", result.counterexample


@pytest.mark.parametrize("box", [["(= X_0 0.1)"], ["(>= X_0 0.1)", "(<= X_0 0.7)"], ["(= X_0 (- 0.1))"]],
                         ids=["fixed", "at-the-end", "opposite"])
@pytest.mark.parametrize("unsafe", ["(> (* Y_0 Y_0) (* X_0 X_0))", "(distinct Y_0 X_0)",
                                    "(or (distinct (* Y_0 Y_0) (* X_0 X_0)) (>= Y_0 5.0))"],
                         ids=["larger-square", "distinct", "one-of-two"])
def test_an_output_is_compared_with_the_input_that_gave_it(tmp_path, box, unsafe):
    """The identity returns its input, so no output differs from its input. The float64 number 0.1 is larger than the
    written 0.1, and the output for the one must not be compared with the other."""
    result = n2v.verify(_identity(), _file(tmp_path, box + [unsafe]), methods=("falsify", "split"), timeout=20)
    assert result.verdict != "SAT", result.counterexample


def test_a_decimal_of_an_output_is_no_decimal_of_an_input(tmp_path):
    """The float64 number 0.1 is larger than 1/10, so its square is not below 0.01. Only the limit of the output is
    written as 0.1, and that does not make the input 0.1 the number 1/10."""
    spec = load_vnnlib(_file(tmp_path, _BOX + ["(<= (* X_0 X_0) 0.01)", "(<= Y_0 0.1)", "(>= (* Y_0 Y_0) 0)"]))
    assert Fraction(0.1) ** 2 > Fraction("0.01")
    assert not holds_as_written(spec, [0.1], [0.05]) and holds_as_written(spec, [np.nextafter(0.1, 0)], [0.05])


@pytest.mark.parametrize("asserts, x", [
    (_BOX + [f"(>= Y_0 {_BELOW_1})"], 1.0),
    (["(>= X_0 1)", "(<= X_0 2)", f"(<= Y_0 {_ABOVE_1})"], 1.0),
    (["(= X_0 0.1)", "(>= Y_0 0.05)"], 0.1),
    (["(= X_0 0.1)", "(>= (+ Y_0 0.1) 0.2)"], 0.1),
    (["(= X_0 0.1)", "(>= (* Y_0 X_0) 0.005)"], 0.1),
], ids=["at-least", "at-most", "fixed-input", "sum", "product-with-the-fixed-input"])
def test_a_point_on_a_written_limit_is_found(tmp_path, asserts, x):
    result = n2v.verify(_identity(), _file(tmp_path, asserts), timeout=20)
    assert result.verdict == "SAT" and result.counterexample.x.reshape(-1).tolist() == [x]


def test_a_name_of_a_float_type_keeps_the_nearest_number(tmp_path):
    path = tmp_path / "p.vnnlib"
    path.write_text(f"""(vnnlib-version <2.0>)
(declare-network N (declare-input X float64 [1]) (declare-output Y float64 [1]))
(assert (and (>= X[0] 0.0) (<= X[0] 1.0)))
(assert (>= Y[0] {_ABOVE_1}))
""")
    assert n2v.verify(_identity(), str(path), timeout=20).verdict == "SAT"


_HOLDS = {"<=": lambda a, b: a <= b, "<": lambda a, b: a < b, ">=": lambda a, b: a >= b, ">": lambda a, b: a > b,
          "=": lambda a, b: a == b}


def _draw(rng):
    """A decimal of 18 digits, and a value that is its nearest float64 number or a neighbor of that one."""
    text = f"{rng.integers(-3, 4)}.{rng.integers(10 ** 17, 10 ** 18)}"
    value = float(text)
    return text, float(rng.choice([value, value, np.nextafter(value, -9.0), np.nextafter(value, 9.0)]))


@pytest.mark.parametrize("form", ["plain", "or", "sum"])
def test_replay_agrees_with_the_text_in_fractions(tmp_path, form):
    """Random comparisons at outputs next to their limits: the replay accepts an output exactly when the text holds,
    and what a proof covers holds every real output that the text accepts."""
    rng = np.random.default_rng(5)
    accepted = rejected = nearest_differs = 0
    for _ in range(150):
        rows = []
        for i in range(2):
            text, value = _draw(rng)
            rows.append((str(rng.choice(["<=", ">=", "<=", ">=", "<", ">", "="])), i, text, value))
        cells = [f"({op} Y_{i} {text})" for op, i, text, _ in rows]
        y = np.array([value for *_, value in rows])
        truth = [_HOLDS[op](Fraction(value), Fraction(text)) for op, _, text, value in rows]
        nearest = [_HOLDS[op](value, float(text)) for op, _, text, value in rows]
        if form == "or":
            cells, wanted, rough = [f"(or {' '.join(cells)})"], any(truth), any(nearest)
        elif form == "sum":
            cells = [f"({op} (+ Y_{i} X_0) {text})" for op, i, text, _ in rows]     # X_0 is 0
            wanted, rough = all(truth), all(nearest)
        else:
            wanted, rough = all(truth), all(nearest)
        spec = load_vnnlib(_file(tmp_path, ["(= X_0 0)"] + cells, outputs=2))
        pair, tensors = spec["pairs"][0], spec.get("tensors")
        fed = np.append(y, 0.0) if tensors and tensors["inputs_read"] else y
        found = check_witness(lambda x: fed, np.zeros(1), pair["lb"], pair["ub"], unsafe_groups(pair["prop"]),
                              assertions=spec if "assertions" in spec else None, input_type=np.float64)
        assert (found is not None) == wanted, (cells, y)
        accepted, rejected, nearest_differs = accepted + wanted, rejected + (not wanted), \
            nearest_differs + (rough != wanted)
        # The written limits themselves are real outputs, and most of them are no float64 numbers.
        exact = [Fraction(text) for _, _, text, _ in rows] + [Fraction(0)] * (fed.size - 2)
        if all(op in ("<=", ">=", "=") for op, *_ in rows):
            for group in unsafe_groups(pair.get("outward", pair)["prop"]):
                assert any(all(_row_holds(half, r, exact) for r in range(half.G.shape[0])) for half in group), cells
    assert min(accepted, rejected, nearest_differs) > 10


def _row_holds(half, r, y):
    total = sum(Fraction(float(c)) * v for c, v in zip(half.G[r], y))
    end = Fraction(float(half.g[r, 0]))
    return total < end or (total == end and not half.strict[r])
