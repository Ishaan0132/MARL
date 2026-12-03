"""Common agent interface shared by all four MARL prototypes."""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np
import torch


class BaseMARLAgent:
    """Minimal interface used by the trainer and evaluation loops.

    All algorithms act on a single timestep (N agents at once, batched
    internally) and consume stacked episode batches from src/rollout.py.
    """

    name = "base"

    def __init__(self, obs_dim: int, state_dim: int, n_agents: int,
                 device: str = "cpu", seed: Optional[int] = None):
        self.obs_dim = obs_dim
        self.state_dim = state_dim
        self.n_agents = n_agents
        self.device = torch.device(device)
        self.rng = np.random.default_rng(seed)
        torch.manual_seed(seed if seed is not None else 0)

    # ------------------------------------------------------------------ #
    def act(self, obs: np.ndarray, state: np.ndarray, greedy: bool = False
            ) -> Tuple[np.ndarray, np.ndarray, Dict[str, np.ndarray]]:
        """Choose joint actions.

        Returns (actions (N,), logp (N,), extras dict of numpy arrays that
        the trainer stores into EpisodeData.extras).
        """
        raise NotImplementedError

    def process_episode(self, episode) -> None:
        """Optional per-episode bookkeeping (epsilon decay, cost signals)."""

    def update(self, batch: Dict[str, torch.Tensor]) -> Dict[str, float]:
        """One optimisation step on a stacked batch; returns stats."""
        raise NotImplementedError

    def extra_episode_metrics(self, episode) -> Dict[str, float]:
        """Metrics logged per training episode (e.g. the multiplier lambda)."""
        return {}

    def set_progress(self, fraction: float) -> None:
        """Notify the agent of training progress in [0, 1] (entropy annealing)."""

    def register_eval_violation(self, violation: float) -> None:
        """Feed the constraint violation of the deployed (greedy) policy back
        into the agent, e.g. for dual ascent on the evaluation policy."""
