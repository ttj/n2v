# How to get the sets of an intermediate layer

[`n2v.reach`](#n2v.reach) returns the sets behind the last layer. The record of the run counts the sets behind the other layers and does not keep them. To get them, run `n2v.reach` on the part of the network that ends at the layer.

## A chain of layers

The attribute `layers` of an [`n2v.NeuralNetwork`](#n2v.NeuralNetwork) lists the layers of a network in which each layer reads only the one before it. The first `k` of them are a network of their own:

```python
import numpy as np
import torch
import torch.nn as nn

import n2v

model = nn.Sequential(nn.Linear(2, 3), nn.ReLU(), nn.Linear(3, 2))
with torch.no_grad():
    model[0].weight.copy_(torch.tensor([[1.0, 0.5], [-0.5, 1.0], [1.0, -1.0]]))
    model[0].bias.zero_()
    model[2].weight.copy_(torch.tensor([[1.0, -1.0, 1.0], [1.0, 1.0, -1.0]]))
    model[2].bias.zero_()
net = n2v.NeuralNetwork(model)
input_set = n2v.Star.from_bounds(np.array([-1.0, -1.0]), np.array([1.0, 1.0]))

for k in range(1, len(net.layers) + 1):
    result = n2v.reach(nn.Sequential(*net.layers[:k]), input_set, "exact")
    lower, upper = result.bounds()
    print(result.record.layers[-1].reference, len(result), "upper bounds", np.round(upper, 3))
```

```text
Linear_1 1 upper bounds [1.5 1.5 2. ]
ReLU_2 6 upper bounds [1.5 1.5 2. ]
Linear_3 6 upper bounds [2.5 2. ]
```

`result` holds the sets behind layer `k`, with everything that a [`ReachResult`](#n2v.ReachResult) offers.

## A network with branches

A network with a residual connection is no chain, and `layers` refuses it with a `NotImplementedError`. Its graph can end at any node:

```python
import copy


class Residual(nn.Module):
    def __init__(self):
        super().__init__()
        self.first, self.second, self.last = nn.Linear(2, 3), nn.Linear(3, 3), nn.Linear(3, 1)

    def forward(self, x):
        h = torch.relu(self.first(x))
        return self.last(h + torch.relu(self.second(h)))


def up_to(net, name):
    """The part of a network that computes the node `name` of its graph."""
    part = copy.deepcopy(net.graph)
    nodes = {node.name: node for node in part.graph.nodes}
    nodes["output"].args = (nodes[name],)
    part.graph.eliminate_dead_code()
    part.recompile()
    return part


torch.manual_seed(0)
net = n2v.NeuralNetwork(Residual().eval())
print([node.name for node in net.graph.graph.nodes])
result = n2v.reach(up_to(net, "add"), input_set, "approx")
print(result.record.layers[-1].reference, "upper bounds", np.round(result.bounds()[1], 3))
```

```text
['x', 'first', 'relu', 'second', 'relu_1', 'add', 'last', 'output']
Add_5 upper bounds [0.371 1.663 0.956]
```

`net.graph` is a `torch.fx.GraphModule`. The names of its nodes come from `forward`, or from the ONNX file of the network, and they stand in the order of the layers that `print(net)` lists.

## What to know

- Each call starts again at the input set, so the sets of all layers together take longer than one run.
- The sets behind a layer are sound like those of the whole network: they hold every value that the layer takes on the input set.
- A network for images needs an `n2v.ImageStar` as its input set, as for a run on the whole network.

## Where to go next

- The layer references and the counts of sets in a run: [How to read the record of a run](read-the-record-of-a-run.md).
- What a rule does: [Reachability, layer by layer](../../overview/reachability.md).
