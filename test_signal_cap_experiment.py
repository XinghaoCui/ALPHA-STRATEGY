"""Small gate for signal-cap walk-forward selection timestamps."""
import numpy as np
import pandas as pd

from walkforward_protocol import CAP_CANDIDATES, rolling_parameter_choice


if __name__ == "__main__":
    dates = pd.date_range("2000-01-31", periods=120, freq="ME")
    rng = np.random.default_rng(31)
    paths = pd.DataFrame(rng.normal(0.004, 0.02, (len(dates), len(CAP_CANDIDATES))),
                         index=dates, columns=CAP_CANDIDATES)
    realised_at = pd.Series(dates.to_series().shift(-1).values, index=dates)
    choice = rolling_parameter_choice(paths, realised_at, dates, reestimate_months=1)
    k = 90
    changed = paths.copy()
    changed.iloc[k:] += np.linspace(0, 100, len(CAP_CANDIDATES))
    changed_choice = rolling_parameter_choice(changed, realised_at, dates, reestimate_months=1)
    np.testing.assert_allclose(choice.iloc[k], changed_choice.iloc[k], equal_nan=True)
    assert choice.dropna().isin(CAP_CANDIDATES).all()
    print("PASS signal-cap selector ignores current and future strategy outcomes")
