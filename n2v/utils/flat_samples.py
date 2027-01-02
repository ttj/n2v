"""The shape of the inputs in a run on many flat samples at once.

The sampled methods draw flat points, one per row, and a network may read each
input in a shape, such as (3, 32, 32).
"""

from typing import Optional, Tuple

import numpy as np
import torch.nn as nn

from n2v.errors import UnsupportedError
from n2v.sets.box import Box


def sample_shape(model: nn.Module, input_size: Optional[tuple], size: int) -> Tuple[int, ...]:
    """The shape of one input of a model without the batch axis, for a run
    on batches of inputs: `input_size` where it is given, else what an ONNX
    file declares after a first axis that is 1 or open, else flat.

    Raises:
        UnsupportedError: An ONNX file whose declared input has no first
            axis of 1, or an open axis after it.
        ValueError: Another number of entries than `size`.
    """
    if input_size is not None:
        shape = tuple(int(d) for d in input_size)
        if int(np.prod(shape)) != size:
            raise ValueError(f"the input_size {shape} of the network has {int(np.prod(shape))} entries, and the given "
                             f"input has {size}")
        return shape
    declared = getattr(model, 'meta', {}).get('onnx_input_shape')
    if declared is None:
        return (size,)
    rest = tuple(declared[1:])
    if len(declared) < 2 or declared[0] not in (None, 1) or None in rest:
        raise UnsupportedError(
            f"A run on batches needs an input with a first axis of 1 and no open axis after it, and "
            f"the ONNX file declares the input {tuple(declared)}")
    if int(np.prod(rest)) != size:
        raise ValueError(
            f"the input has {size} entries and the ONNX file declares the input {tuple(declared)}")
    return rest


class OnFlatSamples(nn.Module):
    """A model as a function of flat samples (N, n): each sample gets the
    shape that the model reads, and its output comes back flat."""

    def __init__(self, model: nn.Module, shape: Tuple[int, ...]):
        super().__init__()
        self.model, self.shape = model, shape
        self.training = model.training

    def forward(self, x):
        y = self.model(x.reshape(x.shape[0], *self.shape))
        if y.shape[0] != x.shape[0]:
            raise UnsupportedError(
                f"the model returns {y.shape[0]} outputs for a batch of {x.shape[0]} inputs, so it "
                f"takes one input at a time; use batch_size=1 where the method has that option")
        return y.reshape(y.shape[0], -1)


def on_flat_samples(model, input_shape: Optional[tuple], input_set):
    """The model for a method that draws flat samples from a Box. A model
    with one input axis, a callable that is no module, and an input set of
    another type (which the method refuses) leave the model as it is."""
    if not isinstance(model, nn.Module) or not isinstance(input_set, Box):
        return model
    shape = sample_shape(model, input_shape, input_set.dim)
    return model if len(shape) == 1 else OnFlatSamples(model, shape)
