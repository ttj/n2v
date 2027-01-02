"""check_support: the rule of every layer of a network, read from its graph."""

from typing import Mapping, Optional

from n2v.nn.neural_network import NeuralNetwork
from n2v.nn.reach import (ReachConfig, calls_without_rule, exact_refusal, layer_methods_and_gaps, layer_references,
                          set_family)
from n2v.reachability.registry import RULES, layer_word
from n2v.results import SupportReport
from n2v.sets import Star


def check_support(model, *, method: str = 'approx', set_type: type = Star,
                  layer_methods: Optional[Mapping[str, str]] = None) -> SupportReport:
    """
    Which rule the sound reach has for each layer of a network, read from
    the graph without a run.

    The report lists every layer with n2v's reference of it, the method
    asked for it and the rule of the table for that method. A layer is a
    gap where the table has no rule for it, and where its method is exact
    while its rule is an over-approximation. Every gap is listed at once,
    where a run stops at the first. A run with the method 'exact' takes a Star
    or an ImageStar only. For another set type the last gap says so, and the
    rows still name the exact rules, which a run with 'approx' can use.

    The rule is looked up for `set_type` and for its image form, since a
    set changes between the two on its way. A function or a method call
    that has a layer with the same meaning is listed as that layer. A call
    that the walk answers itself (a reshape, an identity) is listed without
    a rule and is no gap, and any other call is a gap. A rule can still refuse the sets that reach it.

    Args:
        model: A torch module or a NeuralNetwork.
        method: 'approx' or 'exact', the method of every layer.
        set_type: The class of the input set: Star, ImageStar, ImplicitStar,
            Zono, ImageZono, Box, Hexatope or Octatope.
        layer_methods: The method of single layers, as in `ReachConfig`.

    Returns:
        The report. Printing it shows the table.

    Raises:
        ValueError: A method other than these two ('split' and 'backward'
            decide by the whole question what they take), a key of `layer_methods` that is
            no layer reference of this network and no layer type, or a value of it other than
            these two methods.
        TypeError: `set_type` is no class of an input set, or torch.fx cannot trace the model.
    """
    if method not in ('approx', 'exact'):
        whole = (f". Whether {method!r} takes a network depends on the property as well: "
                 f"n2v.verify(model, spec, methods={method!r}) names what it does not take"
                 if method in ('split', 'backward') else "")
        raise ValueError(f"method must be 'approx' or 'exact', got {method!r}{whole}")
    if not isinstance(set_type, type) or set_type not in {cls for _, cls, _ in RULES}:
        given = set_type.__name__ if isinstance(set_type, type) else f"an object of the type {type(set_type).__name__}"
        raise TypeError(f"set_type must be the class of an input set, such as n2v.Star, got {given}")
    layer_methods = ReachConfig(method=method, layer_methods=layer_methods or {}).layer_methods
    net = model if isinstance(model, NeuralNetwork) else NeuralNetwork(model)
    graph = net.graph
    references = layer_references(graph)
    methods, exact_gaps = layer_methods_and_gaps(
        graph, references, set_type, method, layer_methods)
    family = set_family(set_type)
    modules = {node.name for node in graph.graph.nodes if node.op == 'call_module'}
    # A layer without a rule is listed by the name of its class, which can be the word of a rule by chance.
    unknown = {node.name for node in graph.graph.nodes
               if node.op == 'call_module' and layer_word(graph.get_submodule(node.target)) is None}
    refused = calls_without_rule(graph)
    refusal = exact_refusal(set_type) if method == 'exact' else None
    layers, gaps = [], []
    for name, (reference, word) in references.items():
        asked = methods[name]
        # An exact rule holds every output, so it answers a request for approx.
        wanted = (asked, 'exact') if asked == 'approx' else (asked,)
        rule = None if name in unknown else next((RULES[(word, cls, m)] for m in wanted for cls in family
                                                  if (word, cls, m) in RULES), None)
        if (reference, word) in exact_gaps:
            rule = None
            accept = f". To accept it there, pass layer_methods={{'{reference}': 'approx'}}"
            gaps.append(f"{reference}: the rule of {word} on a {set_type.__name__} is an over-approximation"
                        + ("" if refusal else accept))
        elif rule is None and name in modules:
            gaps.append(f"{reference}: no rule for {word} on a {set_type.__name__}")
        elif name in refused:
            gaps.append(f"{reference}: no rule for the call of {word}{refused[name]}")
        layers.append((reference, word, asked, None if rule is None else rule.__name__))
    if refusal:
        gaps.append(refusal)
    return SupportReport(not gaps, tuple(layers), tuple(gaps))
