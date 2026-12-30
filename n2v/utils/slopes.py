"""
Slopes for a gradient search where a network has none.

The derivative of a sign is 0, and a softmax at the end of a sure classifier
is 1 and 0 to the last bit. A gradient step then stays where it is.
`SearchSlopes` runs a network with the same values and other slopes: each sign
gets the slope of a smooth step, a surrogate as it is common in the training
of such networks, and the numbers before a last softmax are kept for a search
that only compares outputs.

This only steers a search. A candidate is decided by the values of the
network, which stay as they are.
"""

from typing import Optional

import torch
import torch.nn.functional as functional
from torch.overrides import TorchFunctionMode

# The widths of the step that stands for a sign, as shares of the mean size of its arguments. A wide step gives signs
# a slope that no input of a small box can flip, and a narrow one leaves few signs with a slope.
SIGN_WIDTHS = (0.1, 0.3, 0.03, 1.0)

_SIGNS = (torch.sign, torch.Tensor.sign)
_SOFTMAX = (functional.softmax, torch.softmax, torch.Tensor.softmax)


class SmoothSign(torch.autograd.Function):
    """The sign with the slope of a smooth step. `shares` are the widths of the step for the points of a batch in
    turn, in units of the mean size of the numbers."""

    @staticmethod
    def forward(ctx, x, shares):
        ctx.save_for_backward(x)
        ctx.shares = shares
        return torch.sign(x)

    @staticmethod
    def backward(ctx, slope):
        x, = ctx.saved_tensors
        turn = torch.arange(x.shape[0] if x.dim() else 1, device=x.device) % len(ctx.shares)
        shares = x.new_tensor(ctx.shares)[turn]
        width = (x.abs().mean() + 1e-9) * shares.reshape([-1] + [1] * (x.dim() - 1) if x.dim() else [])
        return slope / (1 + (x / width) ** 2) / width, None


class SearchSlopes(TorchFunctionMode):
    """The context in which a network runs with slopes for the search. `share` is the width for its signs."""

    def __init__(self, share: float = SIGN_WIDTHS[0]):
        super().__init__()
        self.shares, self._softmax = (share,), None

    def __torch_function__(self, func, types, args=(), kwargs=None):
        if func in _SIGNS and len(args) == 1 and not kwargs and args[0].is_floating_point():
            return SmoothSign.apply(args[0], self.shares)
        out = func(*args, **(kwargs or {}))
        if func in _SOFTMAX and args:
            self._softmax = (args[0], out)
        return out

    def before_softmax(self, output: torch.Tensor) -> Optional[torch.Tensor]:
        """The numbers that the last softmax took, when `output` is its result or a view of it with all entries,
        else None."""
        if self._softmax is None:
            return None
        given, result = self._softmax
        same = output.untyped_storage().data_ptr() == result.untyped_storage().data_ptr()
        return given if same and output.numel() == result.numel() == given.numel() else None
