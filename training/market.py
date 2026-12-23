"""Vectorised trading simulator: many groups of five stocks traded side by side."""

import numpy as np
import torch

from features import asset_features, group_features

STOCKS = 5
FEE = 0.001


class Market:
    """Features and next-day returns for a set of groups of five stocks."""

    def __init__(self, closes: np.ndarray, groups: np.ndarray):
        groups = np.asarray(groups)
        assets = asset_features(closes)[:, groups]
        self.assets = torch.from_numpy(assets).float()
        self.index = torch.from_numpy(group_features(closes, groups)).float()
        nxt = np.zeros_like(closes)
        nxt[:-1] = closes[1:] / closes[:-1] - 1
        #: `returns[t]` is earned from the close of day t to the close of t + 1.
        self.returns = torch.from_numpy(np.nan_to_num(nxt)[:, groups]).float()
        usable = np.isfinite(assets).all(axis=(2, 3))
        if not usable.any(axis=0).all():
            raise ValueError("A group has a stock with less than a year of history.")
        #: First day on which all five stocks have a full year behind them.
        self.first = torch.from_numpy(usable.argmax(axis=0))
        self.days, self.groups = usable.shape

    def observe(self, day: torch.Tensor, group: torch.Tensor):
        return self.assets[day, group], self.index[day, group]

    def sample(self, size: int, length: int, end: int, rng: torch.Generator):
        """Random groups and start days whose whole episode ends by `end`."""
        group = torch.randint(self.groups, (size,), generator=rng)
        first = self.first[group]
        room = (end - length - first).clamp(min=1)
        day = first + (torch.rand(size, generator=rng) * room).long()
        return day, group


def trade(held: torch.Tensor, target: torch.Tensor, returns: torch.Tensor):
    """One day. `held` and `target` are weights over five stocks and cash.

    Returns the day's portfolio return after fees, the weights it leaves behind
    and the share of the portfolio that changed hands.
    """
    traded = (target[..., :STOCKS] - held[..., :STOCKS]).abs().sum(-1)
    growth = 1 + (target[..., :STOCKS] * returns).sum(-1)
    net = growth - FEE * traded
    grown = target[..., :STOCKS] * (1 + returns)
    after = torch.cat([grown, target[..., STOCKS:]], -1) / growth.unsqueeze(-1)
    return net - 1, after, traded


def random_groups(count: int, stocks: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return np.stack([rng.choice(stocks, STOCKS, replace=False) for _ in range(count)])

