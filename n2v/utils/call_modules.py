"""
Layers for calls of a PyTorch model that only move entries: ``x.transpose(1, 2)``,
``x[:, 0]``, ``x.split(2, 1)`` and ``x.chunk(3, -1)``.

The loader of ONNX files has layers for these operations, but the number of
axes or the length of an axis is stored in them, and a traced PyTorch model
gives neither. The layers here keep the arguments of the call. They are no
subclasses of the layers of the loader, so a function that does not know them
refuses them and never reads an attribute that means something else.
"""

from typing import List, Tuple, Union

import torch
import torch.nn as nn


class SwapAxes(nn.Module):
    """``x.transpose(dim0, dim1)``."""

    def __init__(self, dim0: int, dim1: int):
        super().__init__()
        self.dim0, self.dim1 = dim0, dim1

    def order(self, rank: int) -> List[int]:
        """The order of the axes of a tensor with `rank` axes after the call.

        Raises:
            ValueError: The tensor has no such axis.
        """
        axes = list(range(rank))
        for dim in (self.dim0, self.dim1):
            if not -rank <= dim < rank:
                raise ValueError(f"transpose({self.dim0}, {self.dim1}) of a tensor with {rank} axes")
        axes[self.dim0], axes[self.dim1] = axes[self.dim1], axes[self.dim0]
        return axes

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # noqa: D102
        return x.transpose(self.dim0, self.dim1)

    def extra_repr(self) -> str:  # noqa: D102
        return f"{self.dim0}, {self.dim1}"


class Index(nn.Module):
    """``x[index]`` with whole numbers, slices, ``...`` and ``None`` in the index."""

    def __init__(self, index: Tuple):
        super().__init__()
        self.index = index

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # noqa: D102
        return x[self.index]

    def extra_repr(self) -> str:  # noqa: D102
        return str(self.index)


class SplitAxis(nn.Module):
    """``x.split(sizes, axis)``, and ``x.chunk(chunks, axis)`` with the number of chunks."""

    def __init__(self, axis: int, sizes: Union[int, Tuple[int, ...], None] = None, chunks: Union[int, None] = None):
        super().__init__()
        self.axis, self.sizes, self.chunks = axis, sizes, chunks

    def chunk_sizes(self, length: int) -> List[int]:
        """The number of entries of each part of an axis of `length` entries, as torch cuts it."""
        return [part.shape[0] for part in self._parts(torch.empty(length), 0)]

    def _parts(self, x: torch.Tensor, axis: int) -> Tuple[torch.Tensor, ...]:
        if self.chunks is not None:
            return torch.chunk(x, self.chunks, axis)
        return torch.split(x, self.sizes if isinstance(self.sizes, int) else list(self.sizes), axis)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, ...]:  # noqa: D102
        return self._parts(x, self.axis)

    def extra_repr(self) -> str:  # noqa: D102
        return f"axis={self.axis}, " + (f"chunks={self.chunks}" if self.chunks is not None else f"sizes={self.sizes}")
