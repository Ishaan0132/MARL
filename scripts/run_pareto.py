"""Pareto frontier & threshold sensitivity study (report Section 7.1, milestone 2).

Sweeps the fairness threshold epsilon over {0.05, 0.08, 0.12, 0.16, 0.22, 0.30}
for Fair-MAPPO, evaluates each policy with 25 greedy episodes, and plots the
empirical fairness-efficiency trade-off frontier (evaluation Gini vs social
welfare) against the unconstrained baselines as reference points.

Usage:  python scripts/run_pareto.py [--quick]
"""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from algorithms import ALGORITHMS
from environments.mixed_motive_env import EnvConfig, MixedMotiveResourceEnv
from src.trainer import train
from src.utils import save_json
from scripts.run_pilot import ALGO_ORDER, PRETTY, SEED

EPS_SWEEP = [0.05, 0.08, 0.12, 0.16, 0.22, 0.30]


def train_eval(name: str, epsilon: float, n_agents: int = 4,
               quick: bool = False, **algo_kwargs) -> dict:
    metric = algo_kwargs.pop("metric", "gini")
    train_env = MixedMotiveResourceEnv(EnvConfig.for_regime("asymmetric_hotspot",
                                                           n_agents=n_agents), seed=SEED)
    eval_env = MixedMotiveResourceEnv(EnvConfig.for_regime("asymmetric_hotspot",
                                                           n_agents=n_agents), seed=SEED + 555)
    agent = ALGORITHMS[name](train_env.obs_dim, train_env.state_dim,
                             train_env.n_agents, seed=SEED,
                             epsilon=epsilon, metric=metric, **algo_kwargs)
    result = train(agent, train_env,
                   total_episodes=60 if quick else 260,
                   episodes_per_update=10,
                   eval_env=eval_env, eval_every=20,
                   eval_episodes=3 if quick else 5,
                   final_eval_episodes=3 if quick else 25,
                   epsilon=epsilon, metric=metric)
    ev = result["final_eval"]
    ev["epsilon"] = epsilon
    ev["n_agents"] = n_agents
    ev["lambda_trace"] = result["history"].get("lambda", [])
    return ev


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()

    sweep = []
    for eps in EPS_SWEEP:
        print(f">>> fair_mappo eps={eps} ...", flush=True)
        sweep.append(train_eval("fair_mappo", eps, quick=args.quick))
        print(f"    SW={sweep[-1]['social_welfare']:.1f} G={sweep[-1]['gini']:.3f} "
              f"CVR@own_eps={sweep[-1]['cvr']:.2f}", flush=True)

    baselines = {}
    for name in ["ippo", "mappo", "qmix"]:
        print(f">>> baseline {name} ...", flush=True)
        baselines[name] = train_eval(name, EPS_SWEEP[2], quick=args.quick)

    out_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                           "results", "pareto")
    os.makedirs(out_dir, exist_ok=True)
    save_json({"epsilon_sweep": EPS_SWEEP, "fair_mappo": sweep,
               "baselines": baselines}, os.path.join(out_dir, "pareto_results.json"))

    fig, ax = plt.subplots(figsize=(7.6, 5.4))
    xs = [p["gini"] for p in sweep]
    ys = [p["social_welfare"] for p in sweep]
    ax.plot(xs, ys, "o-", color="tab:red", lw=2, ms=8, label="Fair-MAPPO (ε sweep)")
    for p in sweep:
        ax.annotate(f"ε={p['epsilon']:.2f}", (p["gini"], p["social_welfare"]),
                    textcoords="offset points", xytext=(8, -4), fontsize=8)
    for name, marker in [("ippo", "s"), ("mappo", "^"), ("qmix", "D")]:
        b = baselines[name]
        ax.scatter(b["gini"], b["social_welfare"], marker=marker, s=90,
                   label=PRETTY[name], zorder=5)
    ax.set_xlabel("Evaluation Gini G(R)  (lower = fairer)")
    ax.set_ylabel("Evaluation social welfare  W(R)")
    ax.set_title("Empirical fairness-efficiency Pareto frontier (seed 42)")
    ax.grid(alpha=0.3); ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "pareto_frontier.png"), dpi=140)
    plt.close(fig)
    print(f"\nsaved results to {out_dir}")


if __name__ == "__main__":
    main()
