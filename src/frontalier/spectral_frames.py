"""DataFrame wrappers for spectra, ready to hand to the plotting helpers."""

from typing import Mapping

import numpy as np
import pandas as pd


def energy_grid(mu: float, below: float = 8.0, above: float = 4.0,
                step: float = 0.01) -> np.ndarray:
    """Absolute energy grid around the chemical potential."""
    return np.arange(mu - below, mu + above + step, step)


def from_curves(grid: np.ndarray, mu: float,
                curves: Mapping[str, np.ndarray],
                total: np.ndarray = None) -> pd.DataFrame:
    """Frame with energy relative to ``mu``, optional total, and curves."""
    data = {"energy": grid - mu}
    if total is not None:
        data["total"] = total
    data.update(curves)
    return pd.DataFrame(data)
