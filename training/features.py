"""Turn closing prices into inputs that mean the same thing in any year.

The first model read raw dollars, so NVDA at $140 was a number it had never
seen in training. Everything here is a ratio: returns measured in units of the
stock's own volatility, volatility against a fixed reference, distance from the
one-year high. Row `t` uses closes up to and including day `t`, nothing later.
"""

import numpy as np

#: Days of history needed before the first decision.
WARMUP = 252
HORIZONS = (5, 21, 63, 126, 252)
ASSET_FEATURES = len(HORIZONS) + 4
GROUP_FEATURES = len(HORIZONS) + 4
REFERENCE_VOL = 0.25 / np.sqrt(252)


def _window_sum(x: np.ndarray, n: int) -> np.ndarray:
    total = np.cumsum(np.vstack([np.zeros_like(x[:1]), x]), axis=0)
    out = np.full_like(x, np.nan)
    out[n - 1 :] = total[n:] - total[:-n]
    return out


def _window_std(x: np.ndarray, n: int) -> np.ndarray:
    mean = _window_sum(x, n) / n
    return np.sqrt(np.maximum(_window_sum(x * x, n) / n - mean**2, 1e-10))


def _window_max(x: np.ndarray, n: int) -> np.ndarray:
    out = np.full_like(x, np.nan)
    view = np.lib.stride_tricks.sliding_window_view(x, n, axis=0)
    out[n - 1 :] = view.max(axis=-1)
    return out


def series_features(returns: np.ndarray) -> np.ndarray:
    """`[days, series]` log returns to `[days, series, 9]`. Row 0 is not used."""
    vol21, vol63 = _window_std(returns, 21), _window_std(returns, 63)
    level = np.cumsum(returns, axis=0)
    columns = [
        np.clip(_window_sum(returns, h) / (vol63 * np.sqrt(h)), -3, 3)
        for h in HORIZONS
    ]
    columns += [
        np.clip(returns / vol63, -3, 3),
        np.clip(np.log(vol63 / REFERENCE_VOL), -2, 2),
        np.clip(np.log(vol21 / vol63), -2, 2),
        np.clip((level - _window_max(level, WARMUP)) / (vol63 * np.sqrt(252)), -3, 0),
    ]
    return np.stack(columns, axis=-1).astype(np.float32)


def log_returns(closes: np.ndarray) -> np.ndarray:
    """First row is zero, and so are days before a stock existed."""
    out = np.zeros_like(closes)
    out[1:] = np.diff(np.log(closes), axis=0)
    return np.nan_to_num(out)


def asset_features(closes: np.ndarray) -> np.ndarray:
    """`[days, stocks, 9]`, NaN until a stock has a full year of history."""
    out = series_features(log_returns(closes))
    alive = np.cumsum(~np.isnan(closes), axis=0) > WARMUP
    out[~alive] = np.nan
    return out


def group_features(closes: np.ndarray, groups: np.ndarray) -> np.ndarray:
    """`[days, groups, 9]`: the same features for each group's equal-weight index."""
    simple = np.expm1(log_returns(closes))
    index = np.log1p(simple[:, groups].mean(axis=2))
    return series_features(index)
