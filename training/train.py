"""Train one policy. Two learners share the simulator and the network.

`ppo`     Proximal Policy Optimization from Stable-Baselines3, as before.
`direct`  Gradient ascent through the simulator. Trades here do not move prices,
          so the effect of a weight on the result is known exactly and does not
          have to be estimated from noisy trials.

`steady`  `direct`, held back so it cannot memorise the past: it trades once a
          week, pays for straying from equal weights, and stops at the point that
          did best on two years kept out of its training.

All maximise log growth after fees minus `risk / 2` times the squared daily
return, a penalty on large swings.
"""

import numpy as np
import torch
from torch import nn

from market import STOCKS, Market, random_groups, trade
from policy import AllocationNet

EPISODE = 63
WEEK = 5
VALIDATION_DAYS = 504
#: Price of moving away from equal weights, on the squared daily difference.
ACTIVE_PENALTY = 20.0


def utility(net: torch.Tensor, risk: float) -> torch.Tensor:
    return torch.log1p(net) - 0.5 * risk * net**2


def random_holdings(size: int, rng: torch.Generator) -> torch.Tensor:
    """Starting positions from concentrated to spread out."""
    raw = -torch.log(torch.rand(size, STOCKS + 1, generator=rng).clamp(min=1e-6))
    raw[:, STOCKS] *= torch.rand(size, generator=rng)
    return raw / raw.sum(-1, keepdim=True)


def train_direct(market, end, seed, risk, updates=1500, batch=256, lr=1e-3, **_):
    torch.manual_seed(seed)
    rng = torch.Generator().manual_seed(seed)
    net = AllocationNet(dropout=0.1)
    optimiser = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-2)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, updates)
    for _ in range(updates):
        day, group = market.sample(batch, EPISODE, end, rng)
        held = random_holdings(batch, rng)
        total = 0.0
        for step in range(EPISODE):
            assets, index = market.observe(day + step, group)
            target = net.allocate(assets, index, held)
            result, held, _ = trade(held, target, market.returns[day + step, group])
            total = total + utility(result, risk).mean()
        optimiser.zero_grad()
        (-total / EPISODE * 252).backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        optimiser.step()
        schedule.step()
    return net.eval()


def train_steady(market, end, seed, risk, updates=600, batch=256, lr=1e-3, **_):
    from backtest import run

    torch.manual_seed(seed)
    rng = torch.Generator().manual_seed(seed)
    net = AllocationNet(dropout=0.2)
    optimiser = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=0.1)
    begin = end - VALIDATION_DAYS
    best, kept = -np.inf, None
    for update in range(updates + 1):
        if update % 50 == 0:
            net.eval()
            daily = torch.from_numpy(run(market, [net], begin, end, every=WEEK)[0])
            value = utility(daily, risk).mean().item()
            if value > best:
                best, kept = value, {k: v.clone() for k, v in net.state_dict().items()}
            net.train()
        day, group = market.sample(batch, EPISODE, begin, rng)
        held = random_holdings(batch, rng)
        total = 0.0
        for step in range(EPISODE):
            target = held
            if step % WEEK == 0:
                assets, index = market.observe(day + step, group)
                target = net.allocate(assets, index, held)
            returns = market.returns[day + step, group]
            result, held, _ = trade(held, target, returns)
            active = result - returns[..., :STOCKS].mean(-1)
            total = total + (utility(result, risk) - 0.5 * ACTIVE_PENALTY * active**2).mean()
        optimiser.zero_grad()
        (-total / EPISODE * 252).backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        optimiser.step()
    net.load_state_dict(kept)
    return net.eval()


def train_ppo(market, end, seed, risk, steps=6_000_000, envs=512, **_):
    from stable_baselines3 import PPO

    from ppo_env import AllocationPolicy, MarketEnv

    env = MarketEnv(market, end, envs, risk, seed)
    model = PPO(
        AllocationPolicy,
        env,
        n_steps=EPISODE,
        batch_size=envs * EPISODE // 8,
        n_epochs=5,
        learning_rate=lambda left: 1e-3 * left + 1e-5,
        gamma=0.9,
        gae_lambda=0.9,
        ent_coef=0.0,
        target_kl=0.03,
        policy_kwargs={"log_std_init": np.log(0.15)},
        seed=seed,
        device="cpu",
    )
    model.learn(steps)
    return model.policy.net.eval()


LEARNERS = {"direct": train_direct, "steady": train_steady, "ppo": train_ppo}


def train(closes: np.ndarray, end: int, learner: str, seed: int, risk: float, **options):
    """Train on random groups of five, on days strictly before row `end`."""
    torch.set_num_threads(1)
    history = closes[: end + 1]
    usable = np.flatnonzero((~np.isnan(history)).sum(axis=0) > 252 * 3)
    groups = usable[random_groups(400, len(usable), seed)]
    market = Market(history, groups)
    return LEARNERS[learner](market, end, seed, risk, **options)
