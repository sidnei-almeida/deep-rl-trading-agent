"""Adapters that let Stable-Baselines3 train `AllocationNet` on `Market`."""

import numpy as np
import torch
from gymnasium import spaces
from stable_baselines3.common.distributions import DiagGaussianDistribution
from stable_baselines3.common.policies import ActorCriticPolicy
from stable_baselines3.common.vec_env import VecEnv

from features import ASSET_FEATURES, GROUP_FEATURES
from market import STOCKS, trade
from policy import AllocationNet

ASSETS = STOCKS * ASSET_FEATURES
OBSERVATION = ASSETS + GROUP_FEATURES + STOCKS + 1


def split(obs: torch.Tensor):
    assets, index, held = obs.split([ASSETS, GROUP_FEATURES, STOCKS + 1], -1)
    return assets.reshape(*obs.shape[:-1], STOCKS, ASSET_FEATURES), index, held


class MarketEnv(VecEnv):
    """Episodes of 63 days on random groups, all stepped as one batch.

    The reward is the utility over an equal-weight portfolio of the same group
    on the same day. Subtracting it does not change which policy is best, but
    removes most of the market noise the critic could never predict.
    """

    def __init__(self, market, end, envs, risk, seed, length=63):
        from train import random_holdings, utility

        self.market, self.end, self.risk, self.length = market, end, risk, length
        self.rng = torch.Generator().manual_seed(seed)
        self._holdings, self._utility = random_holdings, utility
        super().__init__(
            envs,
            spaces.Box(-np.inf, np.inf, (OBSERVATION,), np.float32),
            # Logits. They stay within a few units, so the bounds never bind.
            spaces.Box(-20, 20, (STOCKS + 1,), np.float32),
        )

    def _observe(self):
        assets, index = self.market.observe(self.day, self.group)
        return torch.cat([assets.flatten(1), index, self.held], -1).numpy()

    def reset(self):
        self.day, self.group = self.market.sample(
            self.num_envs, self.length, self.end, self.rng
        )
        self.held = self._holdings(self.num_envs, self.rng)
        self.steps = 0
        return self._observe()

    def step_async(self, actions):
        self.actions = torch.from_numpy(actions)

    def step_wait(self):
        returns = self.market.returns[self.day, self.group]
        target = torch.softmax(self.actions, -1)
        net, self.held, _ = trade(self.held, target, returns)
        reward = self._utility(net, self.risk) - self._utility(returns.mean(-1), self.risk)
        self.day = self.day + 1
        self.steps += 1
        done = self.steps == self.length
        infos = [{} for _ in range(self.num_envs)]
        obs = self._observe()
        if done:
            for i, info in enumerate(infos):
                info["terminal_observation"] = obs[i]
                info["TimeLimit.truncated"] = True
            obs = self.reset()
        # Scaled so the critic's targets are near one.
        return obs, reward.numpy() * 1000, np.full(self.num_envs, done), infos

    def close(self):
        pass

    def get_attr(self, attr_name, indices=None):
        return [getattr(self, attr_name, None)] * self.num_envs

    def set_attr(self, attr_name, value, indices=None):
        raise NotImplementedError

    def env_method(self, method_name, *args, indices=None, **kwargs):
        raise NotImplementedError

    def env_is_wrapped(self, wrapper_class, indices=None):
        return [False] * self.num_envs


class AllocationPolicy(ActorCriticPolicy):
    """SB3 policy whose action means are the logits of `AllocationNet`."""

    def _build(self, lr_schedule):
        self.net = AllocationNet()
        self.action_dist = DiagGaussianDistribution(STOCKS + 1)
        self.log_std = torch.nn.Parameter(torch.full((STOCKS + 1,), self.log_std_init))
        self.optimizer = self.optimizer_class(
            self.parameters(), lr=lr_schedule(1), **self.optimizer_kwargs
        )

    def _outputs(self, obs):
        logits, value = self.net(*split(obs))
        return self.action_dist.proba_distribution(logits, self.log_std), value

    def forward(self, obs, deterministic=False):
        dist, value = self._outputs(obs)
        action = dist.get_actions(deterministic=deterministic)
        return action, value, dist.log_prob(action)

    def evaluate_actions(self, obs, actions):
        dist, value = self._outputs(obs)
        return value, dist.log_prob(actions), dist.entropy()

    def predict_values(self, obs):
        return self.net(*split(obs))[1]

    def get_distribution(self, obs):
        return self._outputs(obs)[0]

    def _predict(self, observation, deterministic=False):
        return self.get_distribution(observation).get_actions(deterministic)
