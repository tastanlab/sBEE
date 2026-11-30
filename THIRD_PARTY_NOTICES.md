# Third-party notices

The sBEE code is released under the MIT License (see `LICENSE`). The files
below are copied or adapted from other projects and remain under their
original licenses.

## scIB

- Files: `silhouette_batch.py`, `graph_connectivity_per_celltype.py`
- Source: https://github.com/theislab/scib
- License: MIT. The full text is in `licenses/scib_LICENSE.txt`.
- `graph_connectivity_per_celltype.py` was modified to report graph
  connectivity per cell type.

## scib-metrics

- File: `bras_per_cell_type.py`
- Source: https://github.com/YosefLab/scib-metrics
- License: BSD 3-Clause. The full text is in `licenses/scib-metrics_LICENSE.txt`.
- This file was adapted from the BRAS implementation in scib-metrics to
  return a score for each cell. It also calls
  `scib_metrics.utils.silhouette_samples`.

## kBET

- File: `orig_kbet_rejection_with_neighbors.R`
- Source: https://github.com/theislab/kBET
- Authors: Maren Büttner, Alex Wolf, Fabian Theis
- License: Apache License 2.0. The full text is in `licenses/kBET_LICENSE.txt`.
- This file was modified to save the rejection status of each cell together
  with its neighbors.
