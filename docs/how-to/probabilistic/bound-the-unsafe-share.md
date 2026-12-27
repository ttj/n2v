# How to bound the share of unsafe inputs

This guide answers a question that `verify` leaves open when it returns `UNKNOWN`: how many inputs of the box can be unsafe at all? [`n2v.unsafe_share`](#n2v.unsafe_share) proves a part of the box, draws inputs from the rest, and returns a range for the share of unsafe inputs.

## Get a range instead of an unknown

The network computes `|x1| + |x2|`, and an output of at most 0.5 is unsafe. On the box `[-1, 1]^2` these are exactly 12.5 % of the inputs:

```python
import numpy as np
import torch

import n2v

net = torch.nn.Sequential(torch.nn.Linear(2, 4, bias=False), torch.nn.ReLU(), torch.nn.Linear(4, 1, bias=False)).double().eval()
net[0].weight.data = torch.tensor([[1.0, 0], [-1, 0], [0, 1], [0, -1]], dtype=torch.float64)
net[2].weight.data = torch.ones(1, 4, dtype=torch.float64)
unsafe = n2v.HalfSpace([[1.0]], [0.5])        # y <= 0.5
spec = n2v.Spec.from_box([-1.0, -1.0], [1.0, 1.0], unsafe)

print(n2v.unsafe_share(net, spec, seconds=60, max_parts=2000, draws=10_000))
```

```text
With confidence 1 - 0.001, between 12.38% and 12.75% of the inputs are unsafe. Proved to be safe: all but 14.90% (8438 of 10000 draws are unsafe)
```

`max_parts` makes the example repeatable. Usually you give only `seconds`.

## Read the result

- `lower` and `upper` are the range, and `beta` is the probability that it misses the share.
- `open_share` is the part of the box without a proof. The share of unsafe inputs is never above it. That holds with certainty.
- `proved` is `True` only if the whole box is proved. "No unsafe input found" is not a proof.
- `counterexample` is an unsafe input that the network itself confirms, if one was drawn.

## What the range means

- **It is about random inputs.** The share is that of inputs drawn uniformly from the box. Somebody who searches for an unsafe input can find one even if the share is tiny. Against an attacker only `proved` counts.
- **Few inputs work best.** With about 10 inputs or fewer, a large part of the box can be proved, and the range gets much narrower than the one from sampling alone. With many inputs nearly everything stays open.
- **Fix the number of draws first.** Do not repeat the call with another seed because the range is not what you hoped for.
- **Rounding is covered.** Safe and unsafe are meant for the exact function of the network. A draw whose own rounding error could change the answer widens the range.

The network must be a chain of Linear and ReLU layers. `unsafe_share` refuses any other network.

## Where to go next

- [How to join proofs and samples](join-proofs-and-samples.md) bounds the share of a population that a small change can break.
- [How to certify a property from samples](certify-a-property-from-samples.md) needs no proof and takes every network.
