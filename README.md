# Multisession Geometry

`multisession-geometry` uses samples shared across measurement sessions to align feature spaces and estimate similarities between samples that were never measured together. When similarities vary across sessions, the package can fit a separate embedding for each session.

![Which samples appear in sessions A, B, and C, followed by heatmaps of observed and estimated similarities in the same sample order.](docs/overview.png)

In this synthetic example, 24 of the 62 samples appear in all three sessions. The gray blocks in the middle mark 472 distinct pairs that were never measured together, such as a sample unique to session A paired with one unique to session B. The right panel shows the estimated cosine similarities.

[Run the Jupyter tutorial](examples/analysis.ipynb) · [Synthetic data (CSV)](examples/data/synthetic_views.csv)

## Installation

With Python 3.10 or later, run the following from the repository root.

```sh
python -m pip install .
```

To run the tutorial, install the notebook dependencies and start JupyterLab.

```sh
python -m pip install -e '.[notebook]'
python -m jupyterlab examples/analysis.ipynb
```

## Estimate similarity for an unobserved pair

```python
from multisession_geometry import (
    complete_kernel, make_synthetic_views, merge_observations,
    nystrom_features, pairwise_kernel,
)

data = make_synthetic_views(
    n_common=24, private_sizes=(16, 12, 10), n_latent=3,
    n_features=9, noise=0.05, seed=7,
)
blocks = [pairwise_kernel(x, metric="cosine") for x in data.views]
observed = merge_observations(blocks, data.indices)

# Initialize from the shared-sample columns, then fit all observed pairs.
initial = nystrom_features([k[:, :data.n_common] for k in blocks])[:, :3]
estimated = complete_kernel(observed, rank=3, initial=initial)

# Sample 24 appears only in session A, and sample 41 only in session B.
print(observed[24, 41], round(estimated[24, 41], 2))  # nan 0.43
```

## Use your own data

| Input | Shape in session `s` | Meaning |
| --- | --- | --- |
| `views[s]` | `(n_samples, n_features)` | One row per sample. The number of features can differ across sessions. |
| `indices[s]` | `(n_samples,)` | Global ID of each row. Give the same sample the same ID in every session. IDs are unique within each session and consecutive from zero across the full dataset. |
| `blocks[s]` | `(n_samples, n_samples)` | Symmetric similarity matrix with rows and columns in `indices[s]` order. Set both entries of a missing pair to `NaN`. |

**Align feature spaces.** Fit `GCCA` on the shared samples, with rows in the same order in every session. Use `model.transform(x, view=s)` to project new samples from session `s` into the shared space.

**Estimate one kernel for all samples.** Combine the session blocks with `merge_observations`, then call `complete_kernel`. You can omit `initial` when different sessions share different subsets of samples, provided the observed pairs connect all samples. To use the Nyström initialization shown above, put the shared samples first in the same order in each session, followed by that session’s unique samples. Pass the fully observed columns for the shared samples to `nystrom_features` and arrange the resulting rows in global ID order before calling `complete_kernel`.

**Allow similarities to vary by session.** Use `fit_session_embeddings` with within-session cosine similarities or Pearson correlations. It assigns each sample a unit vector in each session where it appears. Larger values of `alignment` encourage vectors for the same sample to stay closer together. Cross-session dot products are meaningful only in directions that the shared samples adequately span.

```python
from multisession_geometry import fit_session_embeddings

z = fit_session_embeddings(blocks, data.indices, rank=3, alignment=1.0)
within = z[0] @ z[0].T    # Similarities within session A
between = z[0] @ z[1].T   # Rows from session A, columns from session B
```

The tutorial compares the estimators on held-out sample pairs. It also shows how to use `arrangement_distances` to summarize correlation distances between reference and repeat responses. [Jupyter tutorial](examples/analysis.ipynb)

For background on the methods, see [MAXVAR GCCA](https://arxiv.org/abs/1605.09459), [Nyström approximation](https://proceedings.neurips.cc/paper/2000/hash/19de10adbaa1b2ee13f77f679fa1483a-Abstract.html), and [matrix completion from overlapping blocks](https://www.jmlr.org/papers/v24/22-0642.html).

## License

[MIT License](LICENSE)
