# Adapted from scib-metrics (https://github.com/YosefLab/scib-metrics), BSD 3-Clause License. Modified to return a BRAS score for each cell. See THIRD_PARTY_NOTICES.md.
"""BRAS score computed per cell type.

Depends on scib_metrics (for silhouette_samples with mean_other support).
Returns a per-cell DataFrame instead of a single aggregate score.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from scib_metrics.utils import silhouette_samples


def bras_per_cell_type(
    X: np.ndarray,
    labels: np.ndarray,
    batch: np.ndarray,
    chunk_size: int = 256,
    metric: str = "cosine",
    index=None,
) -> pd.DataFrame:
    """BRAS score for each cell.

    Mirrors :func:`scib_metrics.metrics.bras` but returns a per-cell score
    instead of the grand mean.  Each cell's score is ``1 - |silhouette|``,
    computed within its cell type so every batch contributes equally.

    Parameters
    ----------
    X:
        Integrated embedding of shape (n_cells, n_dims).
    labels:
        Cell-type labels of shape (n_cells,).
    batch:
        Batch labels of shape (n_cells,).
    chunk_size:
        Passed to silhouette_samples (controls memory usage).
    metric:
        Distance metric — 'cosine' (BRAS default) or 'euclidean'.
    index:
        Index for the returned DataFrame (e.g. ``adata.obs_names``).
        Defaults to a integer range index.

    Returns
    -------
    pd.DataFrame
        Single column ``"BRAS"`` with one row per cell.
        Cells belonging to a cell type present in fewer than two batches
        are assigned ``float('nan')``.
    """
    labels = np.asarray(labels)
    batch = np.asarray(batch)

    n_cells = len(labels)
    cell_scores = np.full(n_cells, np.nan)

    for ct in np.unique(labels):
        mask = labels == ct
        ct_idx = np.where(mask)[0]
        X_ct = X[mask]
        batch_ct = batch[mask]

        n_batches = len(np.unique(batch_ct))
        if n_batches < 2 or n_batches == X_ct.shape[0]:
            continue

        sil = silhouette_samples(
            X_ct,
            batch_ct,
            chunk_size=chunk_size,
            metric=metric,
            between_cluster_distances="mean_other",
        )

        cell_scores[ct_idx] = 1.0 - np.abs(sil)

    idx = index if index is not None else range(n_cells)
    return pd.DataFrame({"BRAS": cell_scores}, index=idx)


"""
# ---------------------------------------------------------------------------
# Usage example
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    rng = np.random.default_rng(0)
    n = 300
    X = rng.standard_normal((n, 20))
    labels = rng.choice(["T cell", "B cell", "NK cell"], size=n)
    batch = rng.choice(["batch1", "batch2", "batch3"], size=n)

    result = bras_per_cell_type(X, labels, batch)
    print("BRAS per cell (first 5):")
    print(result.head())
    print(f"  Mean per cell type:")
    result["cell_type"] = labels
    print(result.groupby("cell_type")["BRAS"].mean())
"""
