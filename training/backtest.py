"""Run strategies over a test period and compare them after fees."""

import numpy as np
import torch

from market import STOCKS, trade
from policy import equal_start

VOL21, VOL63 = 7, 6  # columns of `series_features`: log(vol21 / vol63), log(vol63 / ref)
REFERENCE_VOL = 0.25


def _with_cash(stocks: torch.Tensor) -> torch.Tensor:
    return torch.cat([stocks, 1 - stocks.sum(-1, keepdim=True)], -1)


def baselines(market):
    """Simple rules a trained policy has to beat to be worth having."""
    fifth = torch.full((market.groups, STOCKS), 1 / STOCKS)

    def equal_monthly(step, assets, index, held):
        return _with_cash(fifth) if step % 21 == 0 else held

    def buy_and_hold(step, assets, index, held):
        return _with_cash(fifth) if step == 0 else held

    def inverse_volatility(step, assets, index, held):
        if step % 21:
            return held
        inverse = torch.exp(-assets[..., VOL63])
        return _with_cash(inverse / inverse.sum(-1, keepdim=True))

    def volatility_target(step, assets, index, held):
        """Equal weights, holding cash when the group swings more than 20% a year."""
        if step % 5:
            return held
        volatility = REFERENCE_VOL * torch.exp(index[..., VOL63] + index[..., VOL21])
        return _with_cash(fifth * (0.20 / volatility).clamp(max=1).unsqueeze(-1))

    return {
        "equal, monthly": equal_monthly,
        "buy and hold": buy_and_hold,
        "inverse volatility": inverse_volatility,
        "volatility target": volatility_target,
    }


@torch.no_grad()
def run(market, strategy, begin, end, delay=0, every=1):
    """Daily returns and turnover, `[days, groups]`.

    `delay=1` trades one day after the decision, to check that the result does
    not depend on dealing at the very close it was computed from. `every=5` asks
    the networks for new weights once a week and holds in between.
    """
    everyone = torch.arange(market.groups)
    held = equal_start(market.groups)
    results, turnover = [], []
    for step, day in enumerate(range(begin, end - 1)):
        seen = torch.full((market.groups,), day - delay)
        assets, index = market.observe(seen, everyone)
        if callable(strategy):
            target = strategy(step, assets, index, held)
        elif step % every:
            target = held
        else:
            target = torch.stack([n.allocate(assets, index, held) for n in strategy]).mean(0)
        net, held, traded = trade(held, target, market.returns[day])
        results.append(net)
        turnover.append(traded)
    return torch.stack(results).numpy(), torch.stack(turnover).numpy()


def score(returns: np.ndarray, turnover: np.ndarray) -> dict[str, np.ndarray]:
    """Per group: yearly growth, Sharpe ratio, worst fall and yearly turnover."""
    curve = np.vstack([np.ones_like(returns[:1]), np.cumprod(1 + returns, axis=0)])
    return {
        "growth": curve[-1] ** (252 / len(returns)) - 1,
        "sharpe": returns.mean(0) / returns.std(0) * np.sqrt(252),
        "fall": (curve / np.maximum.accumulate(curve, axis=0) - 1).min(0),
        "turnover": turnover.mean(0) * 252,
        "final": curve[-1],
    }


def summary(table: dict[str, list[dict]], reference="equal, monthly") -> str:
    """Group 0 is the dashboard's five stocks, the rest are random groups."""
    lines = [
        f"{'':22}|{'random groups':^46}|{'dashboard five':^24}",
        f"{'':22}|{'growth':>8}{'sharpe':>8}{'fall':>8}{'trades':>8}{'beats eq.':>12}  "
        f"|{'growth':>8}{'sharpe':>8}{'fall':>8}",
    ]
    for name, periods in table.items():
        mean = lambda key, pick: float(np.mean([np.mean(p[key][pick]) for p in periods]))
        beats = np.mean(
            [np.mean(p["sharpe"][1:] > r["sharpe"][1:]) for p, r in zip(periods, table[reference])]
        )
        rest, five = slice(1, None), 0
        lines.append(
            f"{name:22}|{mean('growth', rest):8.1%}{mean('sharpe', rest):8.2f}"
            f"{mean('fall', rest):8.1%}{mean('turnover', rest):8.1f}{beats:12.0%}  "
            f"|{mean('growth', five):8.1%}{mean('sharpe', five):8.2f}{mean('fall', five):8.1%}"
        )
    lines.append("\nSharpe by period (random groups):")
    for name, periods in table.items():
        lines.append(f"{name:22} " + " ".join(f"{np.mean(p['sharpe'][1:]):6.2f}" for p in periods))
    return "\n".join(lines)
