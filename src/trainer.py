"""Training driver shared by all algorithms (report Section 5 / 6 protocol)."""

from __future__ import annotations

import time
from typing import Dict, List, Optional

import numpy as np

from environments.mixed_motive_env import MixedMotiveResourceEnv
from src.evaluation import evaluate
from src.fairness_metrics import fairness_snapshot
from src.rollout import build_batch, collect_episode, EpisodeData


def train(agent,
          env: MixedMotiveResourceEnv,
          total_episodes: int = 260,
          episodes_per_update: int = 10,
          eval_env: Optional[MixedMotiveResourceEnv] = None,
          eval_every: int = 20,
          eval_episodes: int = 5,
          final_eval_episodes: int = 25,
          epsilon: float = 0.12,
          metric: str = "gini",
          verbose: bool = False) -> Dict[str, object]:
    """Episode-major PPO/QMIX training loop with periodic evaluation.

    Returns a history dict with per-episode training statistics, evaluation
    traces and the final full evaluation (25 greedy episodes by default).
    """
    eval_env = eval_env if eval_env is not None else env
    history: Dict[str, List[float]] = {
        "episode": [], "social_welfare": [], "gini": [], "min_reward": [],
        "violation": [], "update_loss": [], "eval_episode": [],
        "eval_social_welfare": [], "eval_gini": [], "eval_cvr": [],
    }
    buffer: List[EpisodeData] = []
    last_update_stats: Dict[str, float] = {}
    t0 = time.time()

    for ep_idx in range(total_episodes):
        agent.set_progress(ep_idx / max(1, total_episodes - 1))
        ep = collect_episode(env, agent, greedy=False)
        agent.process_episode(ep)
        buffer.append(ep)

        snap = fairness_snapshot(ep.returns_vec, epsilon=epsilon, metric=metric)
        history["episode"].append(ep_idx)
        history["social_welfare"].append(snap["social_welfare"])
        history["gini"].append(snap["gini"])
        history["min_reward"].append(snap["min_reward"])
        history["violation"].append(snap.get("violation", 0.0))
        for key, val in agent.extra_episode_metrics(ep).items():
            if key not in history:
                history[key] = [np.nan] * (len(history["episode"]) - 1)
            history[key].append(float(val))

        if len(buffer) >= episodes_per_update:
            batch = build_batch(buffer, device=str(agent.device))
            last_update_stats = agent.update(batch)
            buffer = []
            history["update_loss"].append(last_update_stats.get("actor_loss",
                                               last_update_stats.get("qmix_loss", 0.0)))
            if verbose:
                print(f"[{agent.name}] ep {ep_idx + 1}/{total_episodes} "
                      f"SW={snap['social_welfare']:.1f} G={snap['gini']:.3f} "
                      f"loss={history['update_loss'][-1]:.3f} "
                      f"lam={last_update_stats.get('lambda', float('nan')):.2f}")

        if (ep_idx + 1) % eval_every == 0 or ep_idx == total_episodes - 1:
            ev = evaluate(agent, eval_env, n_episodes=eval_episodes,
                          epsilon=epsilon, metric=metric)
            # signed constraint value of the deployed (greedy) policy:
            # negative when the constraint is satisfied with slack
            signed = (ev["gini"] - epsilon) if metric == "gini" \
                else (epsilon - ev["jain"])
            agent.register_eval_violation(signed)
            history["eval_episode"].append(ep_idx + 1)
            history["eval_social_welfare"].append(ev["social_welfare"])
            history["eval_gini"].append(ev["gini"])
            history["eval_cvr"].append(ev["cvr"])

    final_eval = evaluate(agent, eval_env, n_episodes=final_eval_episodes,
                          epsilon=epsilon, metric=metric)
    history["runtime_seconds"] = time.time() - t0
    return {"history": history, "final_eval": final_eval,
            "last_update_stats": last_update_stats}
