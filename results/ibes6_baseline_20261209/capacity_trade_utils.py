"""Small order arithmetic helpers for capacity diagnostics."""
from collections.abc import Mapping


def trade_deltas(current: Mapping, previous: Mapping) -> dict:
    """Return signed orders over the union of current and prior positions."""
    names = set(current) | set(previous)
    return {
        name: float(current.get(name, 0.0)) - float(previous.get(name, 0.0))
        for name in names
    }
