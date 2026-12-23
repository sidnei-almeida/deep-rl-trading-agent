"""Allocation network shared by every stock.

One small network scores each stock from its own features, its difference to the
group and the state of the group, so it learns what makes a stock worth holding
instead of memorising that the fifth input is NVDA. Order does not matter and it
can train on any group of five.

The scores adjust today's weights rather than replace them: doing nothing is the
default, and every trade has to be worth its fee.
"""

import torch
from torch import nn

from features import ASSET_FEATURES, GROUP_FEATURES
from market import STOCKS

FLOOR = 0.01


class AllocationNet(nn.Module):
    def __init__(self, hidden: int = 32, dropout: float = 0.0):
        super().__init__()
        inputs = 2 * ASSET_FEATURES + GROUP_FEATURES + 2
        self.encoder = nn.Sequential(
            nn.Linear(inputs, hidden), nn.Tanh(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden), nn.Tanh(), nn.Dropout(dropout),
        )
        self.stock_score = nn.Linear(hidden, 1)
        self.cash_score = nn.Linear(hidden, 1)
        self.value = nn.Linear(hidden, 1)
        #: How much of today's position carries over, before the sigmoid.
        self.inertia = nn.Parameter(torch.tensor(2.0))
        for layer in (self.stock_score, self.cash_score, self.value):
            nn.init.normal_(layer.weight, std=0.01)
            nn.init.zeros_(layer.bias)
        # Start close to fully invested: about 5% in cash.
        nn.init.constant_(self.cash_score.bias, -0.15)

    def forward(self, assets, index, held):
        """`[..., 5, 9]`, `[..., 9]`, `[..., 6]` to logits `[..., 6]` and value."""
        relative = assets - assets.mean(-2, keepdim=True)
        shared = torch.cat([index, held[..., STOCKS:]], -1)
        shared = shared.unsqueeze(-2).expand(*assets.shape[:-1], -1)
        own = held[..., :STOCKS].unsqueeze(-1)
        hidden = self.encoder(torch.cat([assets, relative, shared, own], -1))
        pooled = hidden.mean(-2)
        scores = torch.cat(
            [self.stock_score(hidden).squeeze(-1), self.cash_score(pooled)], -1
        )
        carried = torch.sigmoid(self.inertia) * torch.log(held.clamp(min=0) + FLOOR)
        return carried + scores, self.value(pooled).squeeze(-1)

    def allocate(self, assets, index, held):
        return torch.softmax(self(assets, index, held)[0], -1)


def equal_start(size: int) -> torch.Tensor:
    """A fifth in each stock, the position the dashboard's replay starts from."""
    held = torch.full((size, STOCKS + 1), 1 / STOCKS)
    held[:, STOCKS] = 0
    return held
