"""Small numerical helpers."""
from scipy.optimize import brentq


def root(f, a: float, b: float) -> float:
    """Root of f in [a, b] (Brent's method)."""
    return brentq(f, a, b)  # pyright: ignore[reportReturnType]  (scipy's stubs also allow a (root, info) tuple)
