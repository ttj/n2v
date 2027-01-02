# Falsification

A search for a counterexample cannot prove a specification, but it can settle a specification that fails, often at a small cost. This chapter explains the searches that n2v runs, how they combine, and how a counterexample is checked on the model before n2v reports it.

## The question

A specification holds when no input of the region $X$ has an output in the unsafe region $U$. A counterexample is one input $x \in X$ with $f(x) \in U$. One counterexample is enough to show that the specification fails, and the verdict is then `SAT`. Finding it needs no set computation. It needs a good guess and one run of the network to confirm it.

The converse does not hold. A search that finds nothing has shown nothing. On the tiny network with the threshold $c = 2.75$ of the [previous chapter](from-sets-to-a-verdict.md), no input reaches output 1 of 2.75 (the largest is 2.5), so every search returns `UNKNOWN`. A search that misses an unsafe input that does exist returns the same `UNKNOWN`, as the threshold $c = 2.49$ shows below. Only a reach stage can tell the two apart, by proving the specification.

## The margin of the unsafe region

The searches look for an input where a margin $m$ is at most 0. For an unsafe region of one set of half-spaces $\{\, y : Gy \le g \,\}$, the margin is the largest violation among its rows:

$$
m(y) = \max_i \ \bigl(G_i y - g_i\bigr), \qquad m(y) \le 0 \iff Gy \le g ,
$$

where $G_i$ is row $i$ of $G$. An unsafe region that is a union of such sets takes the smallest margin of its members, and an intersection of unions the largest margin of its unions, so that $m(y) \le 0$ exactly when $y$ is unsafe. For the property "output 1 is at least $c$" of the tiny network, $m(y) = c - y_1$.

## The attacks

The `method` of a [`FalsifyConfig`](#n2v.FalsifyConfig) names one attack, or several that run in turn. Every attack draws its points in the input box $[l, u]$ and runs the model in the model's own number type.

**Random sampling** (`'random'`) draws `n_samples` points uniformly from the box (500 by default) and runs them through the model in batches. A point whose output is unsafe is run again alone, and only that output decides. Sampling covers the whole box at low cost, but it finds an unsafe set of inputs only in proportion to the share of the box that the set takes.

**Projected gradient descent** (`'pgd'`) follows the gradient of the margin down to 0. It starts from `n_restarts` uniform points of the box (10 by default) and takes `n_steps` steps from each (50 by default):

$$
x^{t+1} = \operatorname{clip}_{[l,\,u]}\Bigl(x^{t} - \eta \odot \operatorname{sign}\bigl(\nabla_x\, m(f(x^{t}))\bigr)\Bigr),
$$

where the step $\eta$ is 1 percent of each side of the box unless `step_size` gives one step for every coordinate, and the clip moves the point back into the box. Every point the descent reaches is checked. The gradient is taken with respect to the input only. The weights of the model are not touched.

**Descent with an adaptive step** (`'apgd'`) starts with a step of 5 percent of each side. When the margin has not improved for a window of steps ($\max(5, \lfloor n_{\text{steps}}/5 \rfloor)$ of them), the step is halved and the descent goes on from the best point found so far.

**Where the gradient is zero.** The derivative of a sign is 0, so a plain descent through a network with Sign layers does not move. Both descents therefore replace this derivative by the one of a smooth step, $1 / (w (1 + (z / w)^2))$ at the argument $z$. The width $w$ is a share of the mean size of the arguments and changes from one start to the next. A softmax at the end of a sure classifier has nearly no slope either. If the specification only compares outputs with each other, the margin that steers the descent is taken from the numbers before that softmax, whose order is the same. Both change only the direction of a step. Whether a point is a counterexample is decided by the outputs of the network as it is.

**A search without gradients** (`'square'`) starts from a uniform point of the box. In each round it builds `batch` candidates (256 by default) from the best point so far. Each candidate changes its own block of coordinates, chosen at random, with probability one half to ends of the box (each coordinate to its lower or its upper end) and otherwise to uniform values inside the box. The block holds a share `p_init` of the coordinates at first (0.3 by default), and the share falls in proportion to the budget spent, to no less than 2 percent. The candidate with the smallest margin replaces the best point when its margin is smaller. The search stops after `n_iters` runs of the model (8000 by default). It needs no gradient, so it also works on networks whose gradient is zero almost everywhere or points the wrong way.

**Linear programs** (`'linear'`) are for unsafe regions of several rows that have to hold together, such as "every output lies within 0.01 of its target". A descent follows one row, the worst one, and its next step can undo what this step gained. And a step by signs moves every input towards an end of its range, while the inputs that meet many rows often lie partly inside. Around almost every input a ReLU network is linear, so there one linear program weighs all rows against each other. With the excess $e = G f(x) - g$ and the slopes $J = G \, \nabla f(x)$ at the present point, it is

$$
\min_{t,\, d} \ t \qquad \text{subject to} \qquad e + J d \le t, \quad l \le x + d \le u, \quad |d| \le r\,(u - l),
$$

with every comparison taken entry by entry. The network is then run at eleven points along the step $d$, and the best one is the start of the next program. Where a ReLU changes its sign before the end of the step, the slopes beyond that point join the next program. The size $r$ grows after a good step and shrinks after a bad one. The search takes `n_restarts` starting points (10 by default), moves most of them by a few random changes first, and solves up to `n_steps` programs from each (50 by default). It ends a descent earlier when the steps stop helping. On a network with smooth layers a program describes the network only near the present point, and the steps get shorter. The idea of a search by linear programs in the linear region around an input is from Bastani et al. (2016).

## How the attacks combine

The method is `'strong'` (the default), which runs `'random'`, then `'apgd'`, then `'linear'` if the unsafe region has several rows that have to hold together, then `'square'`, or one of these attacks or `'pgd'` alone, or one of the combinations `'random+apgd'`, `'random+pgd'`, `'random+pgd+apgd'` and `'random+square'`. The attacks of a combination run in the order written and stop at the first counterexample. Each one is started with the same seed, so a search is repeatable.

The order puts the cheap, broad attack first. Sampling settles a specification whose unsafe inputs fill a visible share of the box. A descent then walks into unsafe inputs that are too few to be hit by chance. Linear programs bring several rows together that the descent keeps jumping between. The search without gradients comes last. It can need the most runs of the model, and it finds counterexamples where the gradient vanishes or leads the descent into a dead end. On the tiny network, with seeds 0, 1 and 2 and the default budgets, the attacks found a counterexample this many times:

| Attack | $c = 2.0$ | $c = 2.49$ | $c = 2.75$ |
|---|---|---|---|
| `'random'` | 3 of 3 | 0 of 3 | 0 of 3 |
| `'pgd'` | 3 of 3 | 3 of 3 | 0 of 3 |
| `'apgd'` | 3 of 3 | 3 of 3 | 0 of 3 |
| `'square'` | 3 of 3 | 3 of 3 | 0 of 3 |
| `'linear'` | 3 of 3 | 3 of 3 | 0 of 3 |
| `'random+apgd'` | 3 of 3 | 3 of 3 | 0 of 3 |
| `'strong'` | 3 of 3 | 3 of 3 | 0 of 3 |

The inputs with output 1 of at least 2.0 fill a triangle with corners $(0.75, -1)$, $(1, -1)$ and $(1, 0)$, of area 0.125, about 3 percent of the box, so of 500 uniform samples about 16 land in it on average. The inputs with output 1 of at least 2.49 fill a triangle of area $5 \times 10^{-5}$ at the corner $(1, -1)$, where output 1 reaches its largest value 2.5. On average one sample in 80,000 lands there, so sampling misses it, while every descent walks to the corner. At $c = 2.75$ there is nothing to find.

```{figure} ../_static/figures/o2_falsification.svg
:alt: The input box of the tiny network with gray contour lines of output 1 at -1, 1 and 2, the region where output 1 is at least 2.0 shaded red near the corner (1, -1), 500 gray sample points spread over the box, a red dot for the counterexample found for c = 2.0, and a black cross at the corner (1, -1). An enlarged view of the corner shows the much smaller red triangle where output 1 is at least 2.49.
:width: 100%

The input box of the tiny network. Gray lines are contour lines of output 1. The red area holds the inputs whose output 1 is at least 2.0, the unsafe inputs for $c = 2.0$. The red dot is the counterexample $x \approx (0.858, -0.868)$ that the default search returns with seed 0. The gray dots are 500 uniform samples of the box, as many as the attack `'random'` draws by default. The enlarged corner shows the unsafe inputs for $c = 2.49$, a triangle too small for uniform samples to hit.
```

## Checking a counterexample on the model

A point that an attack reports is not yet a counterexample. Before n2v reports `SAT`, it checks the point once more on the model. The point is clipped into the box and written in the number type of the model's input. With the default setting, a coordinate that this rounding takes out of the box is moved one step of that type back in. The model is run on this point alone, with batch size 1, in its own number type. The point is a counterexample when it lies in the box, the output is finite, and the output lies in the unsafe region at tolerance 0, with no slack. The counterexample that n2v reports is this point and this output.

So a `SAT` does not rest on a set or on an estimate. It is the output of the model itself at a concrete input. The argument `counterexample_box` of `n2v.verify` and `n2v.falsify` changes which box the check uses. [What a result means](what-a-result-means.md) explains the choice.

## Falsification in n2v

`n2v.verify` runs the search as its first stage by default, on each input region of the specification in turn, and stops at the first counterexample (see [From sets to a verdict](from-sets-to-a-verdict.md)). [`n2v.falsify`](#n2v.falsify) runs the search alone, and its answer is `SAT` with a counterexample or `UNKNOWN`. Both take a [`FalsifyConfig`](#n2v.FalsifyConfig) for the attack and its budget, and a `seed`.

The attacks with gradients and `'square'` need a property in linear form of one network. For a property with products or over two networks, the search draws `n_samples` points and reads no other option of the `FalsifyConfig`.

The search draws its points from the box of each input region.

## Where to go next

- [What a result means](what-a-result-means.md): what a `SAT` promises, and the choice of the box in which a counterexample is accepted.
- [Tutorial step 4](../getting-started/tutorial/step-4-verify-a-specification.md): a counterexample on an image classifier, drawn beside the original image.
- [How to search for a counterexample](../how-to/verification/search-for-a-counterexample.md): the attacks and their settings in code.
- [Settings](../reference/settings.md): every field of `FalsifyConfig` with its default.
- [Glossary](../reference/glossary.md#counterexample): counterexample, falsification and the other terms of this chapter.

## References

- Bastani, O., Ioannou, Y., Lampropoulos, L., Vytiniotis, D., Nori, A., Criminisi, A. "Measuring Neural Net Robustness with Constraints." *NeurIPS 2016*. [arXiv:1605.07262](https://arxiv.org/abs/1605.07262).
