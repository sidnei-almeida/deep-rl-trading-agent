"""The one-time test on 2022-12-29 onwards, days no choice was based on.

    python training/holdout.py direct 1

The new policy replaces the old one only if, on the dashboard's five stocks and
after fees, it ends with more money AND a better Sharpe ratio than the old model
and every simple rule. This rule was written before the first run.
"""

import sys
from pathlib import Path

import numpy as np
import onnx
import onnxruntime
import torch

from backtest import baselines, run, score
from data import CORE, load
from market import STOCKS
from walkforward import EVERY, HOLDOUT_START, SEEDS, ensemble, fit_all, test_market

OLD_MODEL = Path(__file__).parent.parent / "ppo_trader_onnx" / "ppo_policy_100k.onnx"
START = "2022-12-29"


def old_policy(closes: np.ndarray, begin: int, groups: int):
    """The live model: raw cash, shares and dollar prices of the five stocks.

    The exported graph adds random noise to its action. The dashboard uses the
    mean instead, so this reads the layer before the noise.
    """
    model = onnx.load(OLD_MODEL)
    model.graph.output.insert(0, onnx.ValueInfoProto(name="/action_net/Gemm_output_0"))
    session = onnxruntime.InferenceSession(model.SerializeToString())
    name = session.get_inputs()[0].name
    state = {"value": 100_000.0}

    def strategy(step, assets, index, held):
        price = closes[begin + step, : len(CORE)]
        if step:
            before = closes[begin + step - 1, : len(CORE)]
            spent = 0.001 * np.abs(state["target"] - state["held"]).sum()
            state["value"] *= 1 + (state["target"] * (price / before - 1)).sum() - spent
        own = held[0, :STOCKS].numpy()
        shares = own * state["value"] / price
        cash = float(held[0, STOCKS]) * state["value"]
        observation = np.concatenate([[cash], shares, price]).astype(np.float32)[None]
        logits = torch.from_numpy(session.run(None, {name: observation})[0][0])
        target = torch.softmax(logits.double(), -1).float()
        state["target"], state["held"] = target.numpy(), own
        return torch.cat([target, torch.zeros(1)]).expand(groups, -1)

    return strategy


def main(learner: str, risk: float, seeds) -> None:
    prices = load()
    closes = prices.values
    begin, end = int(prices.index.searchsorted(START)), len(prices)
    fit_all([(learner, risk, HOLDOUT_START, seed) for seed in seeds])
    market = test_market(closes, begin)
    nets = ensemble(learner, risk, HOLDOUT_START, seeds)
    every = EVERY.get(learner, 1)
    rows = {
        "NEW": run(market, nets, begin, end, every=every),
        "NEW, one day late": run(market, nets, begin, end, delay=1, every=every),
        "old model": run(market, old_policy(closes, begin, market.groups), begin, end),
        **{k: run(market, v, begin, end) for k, v in baselines(market).items()},
    }
    scores = {name: score(*row) for name, row in rows.items()}
    print(f"{prices.index[begin].date()} to {prices.index[-1].date()}, five stocks, $100,000")
    for name, s in scores.items():
        print(
            f"{name:20} ${s['final'][0] * 1e5:>9,.0f}  sharpe {s['sharpe'][0]:.2f}  "
            f"fall {s['fall'][0]:.1%}  trades {s['turnover'][0]:.1f}x a year"
            + ("" if name == "old model" else f"  | random groups sharpe {s['sharpe'][1:].mean():.2f}")
        )
    rivals = [s for name, s in scores.items() if not name.startswith("NEW")]
    new = scores["NEW"]
    passed = all(new[k][0] > r[k][0] for r in rivals for k in ("final", "sharpe"))
    print("REPLACES THE OLD MODEL" if passed else "DOES NOT REPLACE THE OLD MODEL")


if __name__ == "__main__":
    main(sys.argv[1], float(sys.argv[2]), SEEDS)
