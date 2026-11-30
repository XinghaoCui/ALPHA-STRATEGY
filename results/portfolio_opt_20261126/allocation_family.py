"""Familywise paired bootstrap intervals for the four allocation comparisons."""
from pathlib import Path

import numpy as np
import pandas as pd


def main():
    folder = Path(__file__).resolve().parent
    frame = pd.read_csv(folder / "alloc_monthly.csv")
    panel = frame.loc[frame.fee_bp.eq(10)].pivot(index="realized_month", columns="method", values="net")
    base = panel.pop("iv36_6m").to_numpy()
    if len(panel) != 131 or len(panel.columns) != 4 or not np.isfinite(panel).all().all():
        raise ValueError("Unexpected sample or family size")
    rows = []
    for block in (3, 6, 12):
        rng = np.random.default_rng(20261126)
        batch_values = []
        for _ in range(40):
            starts = rng.integers(0, len(base), size=(500, int(np.ceil(len(base)/block))))
            ix = ((starts[..., None] + np.arange(block)) % len(base)).reshape(500, -1)[:, :len(base)]
            def sh(x):
                return np.sqrt(12) * x.mean(axis=1) / x.std(axis=1, ddof=1)
            batch_values.append(sh(panel.to_numpy()[ix]) - sh(base[ix])[:, None])
        lo, hi = np.quantile(np.vstack(batch_values), [.025/4, 1-.025/4], axis=0)
        for name, lower, upper in zip(panel.columns, lo, hi):
            rows.append(dict(method=name, block=block, lower=lower, upper=upper))
    result = pd.DataFrame(rows)
    result.to_csv(folder / "alloc_family_ci.csv", index=False)
    print(result.to_string(index=False))


if __name__ == "__main__":
    main()
