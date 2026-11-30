"""Allocate inverse-volatility weights subject to a per-leg cap."""
import numpy as np
import pandas as pd


def capped_inverse_vol(sigma: pd.DataFrame, cap: float, *, warmup_equal: bool) -> pd.DataFrame:
    """Unallocatable capital stays in cash. A wholly missing row retains the caller's warmup rule."""
    if not 0 < cap <= 1 or sigma.shape[1] == 0:
        raise ValueError("Invalid cap or empty asset set")
    values = sigma.to_numpy(dtype=float)
    out = np.zeros_like(values)
    for row, vol in enumerate(values):
        active = np.isfinite(vol) & (vol > 0)
        if not active.any():
            out[row] = min(cap, 1 / len(vol)) if warmup_equal else np.nan
            continue
        remaining = 1.0
        while active.any():
            indices = np.flatnonzero(active)
            relative = vol[indices].min() / vol[indices]
            proposed = remaining * relative / relative.sum()
            binding = proposed > cap
            if not binding.any():
                out[row, indices] = proposed
                break
            fixed = indices[binding]
            out[row, fixed] = cap
            remaining = max(0.0, remaining - len(fixed) * cap)
            active[fixed] = False
    return pd.DataFrame(out, index=sigma.index, columns=sigma.columns)
