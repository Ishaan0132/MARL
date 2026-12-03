"""Episode collection, rollout batching and GAE utilities.

All four algorithms (IPPO, MAPPO, QMIX, Fair-MAPPO) are trained through the
same episode-major loop: the trainer collects ``episodes_per_update`` full
episodes through :func:`collect_episode`, lets the agent perform per-episode
bookkeeping via ``process_episode`` (cost signals for Fair-MAPPO, epsilon
decay for QMIX), and then hands a stacked batch to ``agent.update``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np
import torch

from environments.mixed_motive_env import MixedMotiveResourceEnv


@dataclass
class EpisodeData:
    """One full training episode of interaction."""
    obs: np.ndarray            # (T, N, obs_dim)
    next_obs: np.ndarray       # (T, N, obs_dim)  obs shifted by one (last repeats)
    state: np.ndarray          # (T, state_dim)
    next_state: np.ndarray     # (T, state_dim)
    actions: np.ndarray        # (T, N) int
    logp: np.ndarray           # (T, N)
    rewards: np.ndarray        # (T, N) individual rewards
    global_rewards: np.ndarray # (T,)  sum over agents
    done: np.ndarray           # (T,)  1.0 on the terminal step
    cost: np.ndarray           # (T,)  fairness cost signal (0 except terminal)
    returns_vec: np.ndarray    # (N,)  per-agent episode return
    extras: Dict[str, np.ndarray] = field(default_factory=dict)


def collect_episode(env: MixedMotiveResourceEnv, agent, greedy: bool = False) -> EpisodeData:
    """Run one episode with the agent and record the full trajectory."""
    obs, state = env.reset()
    T, N = env.cfg.episode_length, env.n_agents
    obs_list, state_list, act_list, logp_list = [], [], [], []
    rew_list, grew_list, extra_list = [], [], []
    for _ in range(T):
        actions, logp, extras = agent.act(obs, state, greedy=greedy)
        next_obs, next_state, rewards, done, info = env.step(actions)
        obs_list.append(obs.copy())
        state_list.append(state.copy())
        act_list.append(np.asarray(actions, dtype=np.int64))
        logp_list.append(np.asarray(logp, dtype=np.float64).reshape(N))
        rew_list.append(np.asarray(rewards, dtype=np.float64))
        grew_list.append(float(np.sum(rewards)))
        extra_list.append({k: np.asarray(v, dtype=np.float64).reshape(-1)
                           for k, v in extras.items()})
        obs, state = next_obs, next_state
    obs_arr = np.stack(obs_list)
    actions = np.stack(act_list)
    rewards = np.stack(rew_list)
    done = np.zeros(T, dtype=np.float64)
    done[-1] = 1.0
    extras: Dict[str, np.ndarray] = {}
    for key in extra_list[0]:
        extras[key] = np.stack([e[key] for e in extra_list])
    return EpisodeData(
        obs=obs_arr,
        next_obs=np.concatenate([obs_arr[1:], obs_arr[-1:]], axis=0),
        state=np.stack(state_list),
        next_state=np.concatenate([state_list[1:], state_list[-1:]], axis=0),
        actions=actions,
        logp=np.stack(logp_list),
        rewards=rewards,
        global_rewards=np.asarray(grew_list, dtype=np.float64),
        done=done,
        cost=np.zeros(T, dtype=np.float64),
        returns_vec=env.episode_returns.copy(),
        extras=extras,
    )


def build_batch(episodes: List[EpisodeData], device: str = "cpu") -> Dict[str, torch.Tensor]:
    """Stack a list of EpisodeData into tensor batches (episode-major order)."""
    batch: Dict[str, torch.Tensor] = {}
    batch["obs"] = torch.as_tensor(np.concatenate([e.obs for e in episodes]), dtype=torch.float32, device=device)
    batch["next_obs"] = torch.as_tensor(np.concatenate([e.next_obs for e in episodes]), dtype=torch.float32, device=device)
    batch["state"] = torch.as_tensor(np.concatenate([e.state for e in episodes]), dtype=torch.float32, device=device)
    batch["next_state"] = torch.as_tensor(np.concatenate([e.next_state for e in episodes]), dtype=torch.float32, device=device)
    batch["actions"] = torch.as_tensor(np.concatenate([e.actions for e in episodes]), dtype=torch.long, device=device)
    batch["logp"] = torch.as_tensor(np.concatenate([e.logp for e in episodes]), dtype=torch.float32, device=device)
    batch["rewards"] = torch.as_tensor(np.concatenate([e.rewards for e in episodes]), dtype=torch.float32, device=device)
    batch["global_rewards"] = torch.as_tensor(np.concatenate([e.global_rewards for e in episodes]), dtype=torch.float32, device=device)
    batch["done"] = torch.as_tensor(np.concatenate([e.done for e in episodes]), dtype=torch.float32, device=device)
    batch["cost"] = torch.as_tensor(np.concatenate([e.cost for e in episodes]), dtype=torch.float32, device=device)
    batch["returns_vec"] = np.stack([e.returns_vec for e in episodes])  # (E, N) numpy
    for key in episodes[0].extras:
        batch[key] = torch.as_tensor(np.concatenate([e.extras[key] for e in episodes]),
                                     dtype=torch.float32, device=device)
    return batch


def compute_gae(rewards: np.ndarray, values: np.ndarray, dones: np.ndarray,
                gamma: float = 0.99, lam: float = 0.95) -> tuple:
    """Generalized Advantage Estimation, vectorised over the trailing dim.

    rewards / values / dones: (T,) or (T, N) arrays of one episode.
    Returns (advantages, returns_to_go) with the same shape.
    """
    T = rewards.shape[0]
    adv = np.zeros_like(rewards, dtype=np.float64)
    last_gae = np.zeros(rewards.shape[1:], dtype=np.float64)
    for t in reversed(range(T)):
        # bootstrap from the next step, except at episode boundaries
        boot = values[t + 1] if t + 1 < T else 0.0
        boot = np.where(dones[t] > 0.0, 0.0, boot)
        delta = rewards[t] + gamma * boot - values[t]
        last_gae = delta + gamma * lam * np.where(dones[t] > 0.0, 0.0, last_gae)
        adv[t] = last_gae
    returns = adv + values
    return adv, returns


def episode_gini_batch(returns_vec: np.ndarray) -> np.ndarray:
    """Gini coefficient of each episode's return vector (vectorised helper)."""
    from src.fairness_metrics import gini_coefficient
    return np.array([gini_coefficient(r) for r in returns_vec], dtype=np.float64)
