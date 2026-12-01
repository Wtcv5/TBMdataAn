"""B0: Persistence baseline (T_hat(t + h) = T(t), i.e., delta = 0)."""

from __future__ import annotations

import numpy as np

from krtd_exp.dataset import SplitData


def predict_persistence(split: SplitData, n_horizons: int = 3) -> np.ndarray:
    """Return persistence predictions of shape (N, 4, n_horizons)."""
    # y_base has shape (N, 4) -> broadcast to (N, 4, n_horizons)
    return np.repeat(split.y_base[:, :, None], n_horizons, axis=2).astype(np.float32)
