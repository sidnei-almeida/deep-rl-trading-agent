"""Train on the past, test on the next two years, move forward, repeat.

    python training/walkforward.py train      # every learner, period and seed
    python training/walkforward.py report     # development periods, 2013 to 2022

The period after 2022-12-28 is the holdout. `report` never opens it: choices are
made on the development periods and `holdout.py` is run once, at the end.
"""

import itertools
import json
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import torch

from backtest import baselines, run, score, summary
from data import CORE, load
from market import Market, random_groups
from policy import AllocationNet
from train import train

RUNS = Path(__file__).parent / "runs"
HOLDOUT_START = "2022-12-28"
PERIODS = [
    ("2013-01-01", "2015-01-01"),
    ("2015-01-01", "2017-01-01"),
    ("2017-01-01", "2019-01-01"),
    ("2019-01-01", "2021-01-01"),
    ("2021-01-01", HOLDOUT_START),
]
CONFIGS = [(learner, risk) for learner in ("direct", "ppo") for risk in (1.0, 4.0)]
CONFIGS += [("steady", 1.0), ("steady", 4.0)]
SEEDS = range(3)
#: Days between decisions, for learners that do not trade daily.
EVERY = {"steady": 5}


def path(learner, risk, start, seed) -> Path:
    return RUNS / f"{learner}_risk{risk:g}_{start}_seed{seed}.pt"


def fit(job) -> str:
    learner, risk, start, seed = job
    target = path(*job)
    if target.exists():
        return f"{target.name} (kept)"
    prices = load()
    end = int(prices.index.searchsorted(start))
    net = train(prices.values, end, learner, seed, risk)
    if not all(torch.isfinite(p).all() for p in net.parameters()):
        raise RuntimeError(f"{target.name} diverged")
    torch.save(net.state_dict(), target)
    return target.name


def fit_all(jobs, workers=10) -> None:
    RUNS.mkdir(exist_ok=True)
    with ProcessPoolExecutor(workers) as pool:
        for done, future in enumerate(as_completed([pool.submit(fit, j) for j in jobs]), 1):
            print(f"{done}/{len(jobs)} {future.result()}", flush=True)


def ensemble(learner, risk, start, seeds=SEEDS) -> list[AllocationNet]:
    nets = []
    for seed in seeds:
        net = AllocationNet()
        net.load_state_dict(torch.load(path(learner, risk, start, seed)))
        nets.append(net.eval())
    return nets


def test_market(closes, begin, count=300):
    """The dashboard's five stocks first, then random groups never tuned on."""
    usable = np.flatnonzero((~np.isnan(closes[: begin + 1])).sum(axis=0) > 252 * 3)
    groups = usable[random_groups(count, len(usable), 12345)]
    return Market(closes, np.vstack([np.arange(len(CORE)), groups]))


def report() -> None:
    prices = load()
    closes = prices.values
    table = {}
    for start, stop in PERIODS:
        begin, end = (int(prices.index.searchsorted(d)) for d in (start, stop))
        market = test_market(closes, begin)
        entries = dict(baselines(market))
        for learner, risk in CONFIGS:
            entries[f"{learner} risk {risk:g}"] = ensemble(learner, risk, start)
        for name, strategy in entries.items():
            every = EVERY.get(name.split()[0], 1)
            table.setdefault(name, []).append(
                score(*run(market, strategy, begin, end, every=every))
            )
    print(summary(table))
    (RUNS / "development.json").write_text(
        json.dumps({k: [{m: v.tolist() for m, v in p.items()} for p in ps] for k, ps in table.items()})
    )


if __name__ == "__main__":
    if sys.argv[1] == "train":
        starts = [p[0] for p in PERIODS]
        fit_all([(l, r, s, i) for i, s, (l, r) in itertools.product(SEEDS, starts, CONFIGS)])
    else:
        report()
