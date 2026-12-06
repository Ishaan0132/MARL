"""Initial single-seed pilot run (report Section 6 protocol).

Trains IPPO, utilitarian MAPPO, QMIX and Fair-MAPPO on the default
MixedMotiveResourceEnv with seed=42 for 260 episodes each, then evaluates
25 greedy episodes at epsilon = 0.12 and prints/saves the report's pilot
table, training curves and the Fair-MAPPO Lagrange multiplier trace.

Usage:  python scripts/run_pilot.py [--quick]
        --quick reduces episodes/evals for a fast sanity pass.
"""

from __future__ import annotations

import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from algorithms import ALGORITHMS
from environments.mixed_motive_env import EnvConfig, MixedMotiveResourceEnv
from src.trainer import train
from src.utils import save_json

EPSILON = 0.12
SEED = 42
ALGO_ORDER = ["ippo", "mappo", "qmix", "fair_mappo"]
PRETTY = {"ippo": "IPPO (Baseline)", "mappo": "MAPPO (Utilitarian)",
          "qmix": "QMIX (Value Decomp.)", "fair_mappo": "Fair-MAPPO (Lagrangian)"}


def run_algorithm(name: str, total_episodes: int, eval_episodes: int,
                  quick: bool) -> dict:
    train_cfg = EnvConfig.for_regime("asymmetric_hotspot", n_agents=4)
    eval_cfg = EnvConfig.for_regime("asymmetric_hotspot", n_agents=4)
    train_env = MixedMotiveResourceEnv(train_cfg, seed=SEED)
    eval_env = MixedMotiveResourceEnv(eval_cfg, seed=SEED + 555)

    common = dict(epochs=2) if quick else {}
    agent = ALGORITHMS[name](train_env.obs_dim, train_env.state_dim,
                             train_env.n_agents, seed=SEED, **common)
    t0 = time.time()
    result = train(agent, train_env,
                   total_episodes=total_episodes,
                   episodes_per_update=10,
                   eval_env=eval_env,
                   eval_every=40 if quick else 20,
                   eval_episodes=3 if quick else 5,
                   final_eval_episodes=3 if quick else eval_episodes,
                   epsilon=EPSILON)
    result["runtime_seconds"] = time.time() - t0
    return result


def plot_curves(results: dict, out_path: str, lam_out_path: str) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    for name, res in results.items():
        h = res["history"]
        axes[0].plot(h["episode"], h["social_welfare"], alpha=0.75, label=PRETTY[name])
        axes[1].plot(h["episode"], h["gini"], alpha=0.75, label=PRETTY[name])
    axes[0].set_title("Training social welfare per episode")
    axes[0].set_xlabel("Episode"); axes[0].set_ylabel("W_social")
    axes[1].set_title("Training Gini per episode")
    axes[1].set_xlabel("Episode"); axes[1].set_ylabel("Gini G(R)")
    axes[1].axhline(EPSILON, color="red", ls="--", lw=1, label=r"$\varepsilon$ = 0.12")

    fair = results.get("fair_mappo")
    if fair is not None and "lambda" in fair["history"]:
        axes[2].plot(fair["history"]["episode"], fair["history"]["lambda"],
                     color="tab:red", label="lambda (dual ascent)")
        axes[2].plot(fair["history"]["episode"], fair["history"]["violation"],
                     color="tab:blue", alpha=0.6, label="violation G-eps")
        axes[2].set_title("Fair-MAPPO multiplier / violation")
        axes[2].set_xlabel("Episode"); axes[2].legend(fontsize=8)
    for ax in axes:
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=8); axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def print_table(results: dict) -> str:
    header = (f"| {'Algorithm (Prototype)':26s} | {'Social':>8s} | {'Gini':>6s} | "
              f"{'Jain':>6s} | {'Min':>7s} | {'CVR':>6s} | {'Assist':>6s} | Returns [A0..A3] |")
    sep = "|" + "-" * 28 + "|" + "-" * 10 + "|" + "-" * 8 + "|" + "-" * 8 + "|" + \
          "-" * 9 + "|" + "-" * 8 + "|" + "-" * 8 + "|" + "-" * 22 + "|"
    lines = [header, sep]
    for name in ALGO_ORDER:
        ev = results[name]["final_eval"]
        rets = ", ".join(f"{v:.1f}" for v in ev["agent_returns"])
        lines.append(
            f"| {PRETTY[name]:26s} | {ev['social_welfare']:8.2f} | {ev['gini']:6.3f} | "
            f"{ev['jain']:6.3f} | {ev['min_reward']:7.2f} | {100*ev['cvr']:5.1f}% | "
            f"{ev['assist_rate']:6.3f} | [{rets}] |")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    total = 40 if args.quick else 260
    evals = 3 if args.quick else 25

    results = {}
    for name in ALGO_ORDER:
        print(f">>> training {name} ...", flush=True)
        results[name] = run_algorithm(name, total_episodes=total,
                                      eval_episodes=evals, quick=args.quick)
        rt = results[name]["runtime_seconds"]
        print(f"    done in {rt:.1f}s", flush=True)

    print("\n=== PILOT RESULTS (seed=42, eps=0.12) ===")
    print(print_table(results))

    out_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                           "results", "pilot")
    os.makedirs(out_dir, exist_ok=True)
    save_json({name: {"final_eval": results[name]["final_eval"],
                      "runtime_seconds": results[name]["runtime_seconds"],
                      "history": results[name]["history"]} for name in results},
              os.path.join(out_dir, "pilot_results.json"))
    plot_curves(results, os.path.join(out_dir, "training_curves.png"),
                os.path.join(out_dir, "lambda_trace.png"))
    with open(os.path.join(out_dir, "pilot_table.md"), "w",
              encoding="utf-8") as fh:
        fh.write("## Initial Single-Seed Pilot Run (seed=42, 260 episodes, "
                 "25 eval episodes, eps=0.12)\n\n" + print_table(results) + "\n")
    print(f"\nsaved results to {out_dir}")


if __name__ == "__main__":
    main()
