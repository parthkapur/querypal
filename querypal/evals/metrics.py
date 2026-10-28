"""Pure metric helpers for the eval runner (spec 8.2)."""
import math
from datetime import date, datetime
from decimal import Decimal


def _norm(v):
    if isinstance(v, Decimal):
        return float(v)
    if isinstance(v, (date, datetime)):  # gold rows come from JSON, so dates are strings there
        return v.isoformat()
    return v


def _key(v):
    """Sort key for mixed rows. Floats are rounded to 6 significant digits."""
    if v is None:
        return (0, 0.0, "")
    if isinstance(v, (int, float)):  # bool is an int
        f = float(v)
        return (1, float(f"{f:.6g}") if math.isfinite(f) else f, "")
    return (2, 0.0, str(v))


def _same(x, y, tol):
    x, y = _norm(x), _norm(y)
    if x is None or y is None:
        return x is None and y is None
    if isinstance(x, (int, float)) and isinstance(y, (int, float)):
        return math.isclose(x, y, rel_tol=tol, abs_tol=tol)
    return x == y


def rows_equal(a: list[list], b: list[list], ordered: bool = False, tol: float = 1e-6) -> bool:
    """Same rows? Multiset compare unless `ordered`. Numbers match within `tol`; Decimal equals float."""
    if len(a) != len(b):
        return False
    a = [[_norm(v) for v in r] for r in a]
    b = [[_norm(v) for v in r] for r in b]
    if not ordered:
        # ponytail: sort-then-pair. Two floats that differ by less than tol but round to different
        # 6-digit keys can sort apart and give a false mismatch. Rare; use matching if it shows up.
        k = lambda r: [_key(v) for v in r]
        a, b = sorted(a, key=k), sorted(b, key=k)
    return all(len(x) == len(y) and all(_same(u, v, tol) for u, v in zip(x, y)) for x, y in zip(a, b))


def percentile(xs: list[float], p: float) -> float:
    """Nearest-rank percentile, p in 0..100. Empty input gives 0."""
    if not xs:
        return 0
    s = sorted(xs)
    return s[max(0, math.ceil(p / 100 * len(s)) - 1)]
