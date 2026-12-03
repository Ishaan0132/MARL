"""Multi-seed statistical benchmarking (report Section 7.1, milestone 1).

Runs 5 independent seeds across IPPO, utilitarian MAPPO, QMIX and
Fair-MAPPO (260 training episodes each, 25 greedy evaluation episodes at
epsilon = 0.12) and reports mean +/- 95% confidence intervals for every
report-table metric, plus per-seed convergence traces.

Usage:  python scripts/run_benchmark.py [--seeds 5] [--quick]
"""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from algorithms import ALGORITHMS
from environments.mixed_motive_env import EnvConfig, MixedMotiveResourceEnv
from src.trainer import train
from src.utils import mean_ci95, save_csv, save_json
from scripts.run_pilot import ALGO_ORDER, EPSILON, PRETTY


def run_one(name: str, seed: int, quick: bool) -> dict:
    train_env = MixedMotiveResourceEnv(EnvConfig.for_regime("asymmetric_hotspot",
                                                           n_agents=4), seed=seed)
    eval_env = MixedMotiveResourceEnv(EnvConfig.for_regime("asymmetric_hotspot",
                                                           n_agents=4), seed=seed + 555)
    agent = ALGORITHMS[name](train_env.obs_dim, train_env.state_dim,
                             train_env.n_agents, seed=seed)
    result = train(agent, train_env,
                   total_episodes=60 if quick else 260,
                   episodes_per_update=10,
                   eval_env=eval_env,
                   eval_every=20,
                   eval_episodes=3 if quick else 5,
                   final_eval_episodes=3 if quick else 25,
                   epsilon=EPSILON)
    ev = result["final_eval"]
    ev["runtime_seconds"] = result["history"]["runtime_seconds"]
    ev["eval_episode"] = result["history"]["eval_episode"]
    ev["eval_social_welfare"] = result["history"]["eval_social_welfare"]
    ev["eval_gini"] = result["history"]["eval_gini"]
    if "lambda" in result["history"]:
        ev["lambda_trace"] = result["history"]["lambda"]
    return ev


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    seeds = [42, 43, 44, 45, 46][:args.seeds]

    results: dict[str, dict] = {}
    for name in ALGO_ORDER:
        results[name] = {"per_seed": [], "runs": {}}
        for seed in seeds:
            print(f">>> {name} seed={seed} ...", flush=True)
            ev = run_one(name, seed, args.quick)
            results[name]["runs"][str(seed)] = ev
            results[name]["per_seed"].append(ev)
            print(f"    SW={ev['social_welfare']:.1f} G={ev['gini']:.3f} "
                  f"CVR={ev['cvr']:.2f} ({ev['runtime_seconds']:.0f}s)", flush=True)

    # ---- aggregate with 95% confidence intervals -----------------------
    metrics = ["social_welfare", "gini", "jain", "min_reward", "cvr", "assist_rate"]
    summary = {}
    for name in ALGO_ORDER:
        summary[name] = {}
        for m in metrics:
            vals = [r[m] for r in results[name]["per_seed"]]
            mean, half = mean_ci95(vals)
            summary[name][m] = {"mean": mean, "ci95": half,
                                "values": vals}
        ret_mat = np.stack([r["agent_returns"] for r in results[name]["per_seed"]])
        summary[name]["agent_returns_mean"] = ret_mat.mean(axis=0).tolist()

    out_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                           "results", "benchmark")
    os.makedirs(out_dir, exist_ok=True)
    save_json({"epsilon": EPSILON, "seeds": seeds,
               "summary": {k: {m: v for m, v in d.items()} for k, d in summary.items()},
               "runs": results}, os.path.join(out_dir, "benchmark_results.json"))
    rows = []
    for name in ALGO_ORDER:
        row = {"algorithm": PRETTY[name]}
        for m in metrics:
            row[m] = round(summary[name][m]["mean"], 4)
            row[m + "_ci95"] = round(summary[name][m]["ci95"], 4)
        rows.append(row)
    save_csv(rows, os.path.join(out_dir, "benchmark_summary.csv"))

    # ---- convergence curves (mean +/- per-seed spread) -----------------
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))
    for name in ALGO_ORDER:
        eps = results[name]["per_seed"][0]["eval_episode"]
        sw = np.array([r["eval_social_welfare"] for r in results[name]["per_seed"]])
        gini = np.array([r["eval_gini"] for r in results[name]["per_seed"]])
        axes[0].plot(eps, sw.mean(axis=0), label=PRETTY[name])
        axes[0].fill_between(eps, sw.mean(axis=0) - sw.std(axis=0),
                             sw.mean(axis=0) + sw.std(axis=0), alpha=0.15)
        axes[1].plot(eps, gini.mean(axis=0), label=PRETTY[name])
        axes[1].fill_between(eps, np.maximum(gini.mean(axis=0) - gini.std(axis=0), 0),
                             gini.mean(axis=0) + gini.std(axis=0), alpha=0.15)
    axes[1].axhline(EPSILON, color="red", ls="--", lw=1, label=r"$\varepsilon$")
    axes[0].set_title("Evaluation social welfare (mean over seeds)")
    axes[1].set_title("Evaluation Gini (mean over seeds)")
    for ax in axes:
        ax.set_xlabel("Training episode"); ax.grid(alpha=0.3); ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "convergence_curves.png"), dpi=140)
    plt.close(fig)

    print("\n=== MULTI-SEED BENCHMARK (mean +/- 95% CI) ===")
    header = (f"| {'Algorithm':26s} | {'SW':>14s} | {'Gini':>14s} | {'Jain':>14s} | "
              f"{'Min':>14s} | {'CVR':>14s} | {'Assist':>14s} |")
    print(header)
    print("|" + "-" * (len(header) - 2) + "|")
    for name in ALGO_ORDER:
        cells = []
        for m in metrics:
            s = summary[name][m]
            cells.append(f"{s['mean']:.2f} +/- {s['ci95']:.2f}")
        print(f"| {PRETTY[name]:26s} | " + " | ".join(f"{c:>14s}" for c in cells) + " |")
    print(f"\nsaved results to {out_dir}")


if __name__ == "__main__":
    main()
