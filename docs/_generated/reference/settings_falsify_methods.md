| Method | What runs |
|---|---|
| `'random'` | draws `n_samples` uniform points of the box |
| `'pgd'` | projected gradient descent on the margin of the unsafe region, from `n_restarts` uniform starting points, `n_steps` steps each |
| `'apgd'` | projected gradient descent whose step halves when the margin stops improving (Auto-PGD) |
| `'square'` | a random search without gradients: each candidate sets a random share of the inputs to the ends of the box or to uniform values inside it, and each improvement is kept (adapted from the Square Attack) |
| `'linear'` | linear programs that bring all rows of the unsafe region together, each in the region around a point where a ReLU network is linear, from `n_restarts` starting points, at most `n_steps` programs each |
| `'strong'` | 'random', then 'apgd', then 'linear' if several rows of the unsafe region have to hold together, then 'square' |
| `'random+pgd'` | 'random', then 'pgd' |
| `'random+pgd+apgd'` | 'random', then 'pgd', then 'apgd' |
| `'random+square'` | 'random', then 'square' |
| `'random+apgd'` | 'random', then 'apgd' |
