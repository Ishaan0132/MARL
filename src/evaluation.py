"""Evaluation and single-training-run utilities (report Section 5.1 protocol)."""

from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np

from environments.mixed_motive_env import MixedMotiveResourceEnv
from src.fairness_metrics import aggregate_episode_metrics
from src.rollout import collect_episode


def evaluate(agent: object,
             env: MixedMotiveResourceEnv,
             n_episodes: int = 25,
             epsilon: float = 0.12,
             metric: str = "gini") -> Dict[str, float]:
    """Greedy rollout evaluation reproducing the report's pilot protocol.

    Returns the report-table statistics: mean social welfare, Gini, Jain's
    index, worst-case (min) reward, constraint violation rate at ``epsilon``,
    Cooperate-Assist rate, and per-agent mean returns.
    """
    agent.episodes_seen = getattr(agent, "_episodes_seen", 0)
    episodes: List[np.ndarray] = []
    assist_steps, exploit_steps, contribute_steps, idle_steps = 0.0, 0.0, 0.0, 0.0
    total_steps = 0.0
    for _ in range(n_episodes):
        ep = collect_episode(env, agent, greedy=True)
        episodes.append(ep.returns_vec)
        acts = ep.actions                       # (T, N)
        assist_steps += float((acts == 4).sum())
        exploit_steps += float((acts == 2).sum())
        contribute_steps += float((acts == 3).sum())
        idle_steps += float((acts == 0).sum())
        total_steps += acts.size
    metrics = aggregate_episode_metrics(episodes, epsilon=epsilon, metric=metric)
    metrics["assist_rate"] = assist_steps / max(1.0, total_steps)
    metrics["exploit_rate"] = exploit_steps / max(1.0, total_steps)
    metrics["contribute_rate"] = contribute_steps / max(1.0, total_steps)
    metrics["idle_rate"] = idle_steps / max(1.0, total_steps)
    metrics["agent_returns"] = np.mean(np.stack(episodes), axis=0).tolist()
    metrics["episode_returns"] = [e.tolist() for e in episodes]
    metrics["n_episodes"] = float(n_episodes)
    return metrics


def make_env(regime: str = "asymmetric_hotspot", n_agents: int = 4,
             seed: Optional[int] = None, **overrides) -> MixedMotiveResourceEnv:
    from environments.mixed_motive_env import EnvConfig
    cfg = EnvConfig.for_regime(regime, n_agents=n_agents, **overrides)
    return MixedMotiveResourceEnv(cfg, seed=seed)
