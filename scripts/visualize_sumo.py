"""SUMO visualization of trained policies (report Section 1.2, now visual).

Trains (or loads) an agent, rolls one greedy evaluation episode on the
asymmetric-hotspot regime, replays it through a real SUMO network via TraCI
(demand vehicles = backlogs, relays = assist / exploit / contribute events,
zone markers = current action), and renders an animated GIF plus a keyframe
strip.  A static .sumocfg scenario is exported for interactive sumo-gui
viewing, and the whole pipeline also works without a SUMO binary (offline
geometry mode).

Usage:
    python scripts/visualize_sumo.py --algo fair_mappo [--quick] [--gui]
    python scripts/visualize_sumo.py --algo compare          # ippo + fair_mappo
    python scripts/visualize_sumo.py --algo ippo --no-sumo   # offline mode
"""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from environments.mixed_motive_env import EnvConfig, MixedMotiveResourceEnv
from src.trainer import train
from visualization.replay import (record_episode, replay_in_sumo,
                                  replay_offline)
from visualization.render import render_frames
from visualization.sumo_network import (build_network, find_sumo_binary,
                                        load_net)

VIZ_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                       "results", "viz")
SEED = 42
EVAL_SEED = SEED + 777       # distinct stream so the shown episode is fresh


class RandomPolicyAgent:
    """Uniform random policy — used by --random for pipeline smoke tests."""

    name = "random"

    def __init__(self, n_agents: int, n_actions: int, seed: int = 0):
        self.n_agents = n_agents
        self.n_actions = n_actions
        self.rng = np.random.default_rng(seed)
        self.lam = 0.0

    def act(self, obs, state, greedy: bool = False):
        actions = self.rng.integers(0, self.n_actions, size=self.n_agents)
        return actions, np.zeros(self.n_agents), {}

    def set_progress(self, fraction: float) -> None:
        pass


def make_agent(name: str, env: MixedMotiveResourceEnv, episodes: int):
    """Train a fresh agent (report protocol, shortened) or return random."""
    if name == "random":
        return RandomPolicyAgent(env.n_agents, env.n_actions, seed=SEED)
    from algorithms import ALGORITHMS
    agent = ALGORITHMS[name](env.obs_dim, env.state_dim, env.n_agents, seed=SEED)
    train(agent, env, total_episodes=episodes, episodes_per_update=10,
          eval_episodes=3, final_eval_episodes=3, eval_every=40, epsilon=0.12)
    return agent


def visualize(algo: str, episodes: int, use_sumo: bool, skip: int) -> dict:
    net = load_net()                      # geometry (also validates the asset)
    build_network()

    env = MixedMotiveResourceEnv(EnvConfig.for_regime("asymmetric_hotspot"),
                                 seed=EVAL_SEED)
    agent = make_agent(algo, env, episodes)
    record = record_episode(env, agent)
    print(f"[{algo}] greedy episode: SW={record['snapshots'][-1]['social_welfare']:.1f} "
          f"G={record['snapshots'][-1]['gini']:.3f} mode="
          f"{'traci' if use_sumo else 'offline'}", flush=True)

    if use_sumo:
        find_sumo_binary("sumo")          # fail early with a clear message
        record = replay_in_sumo(record, work_dir=os.path.join(VIZ_DIR, "tmp"))
    else:
        record = replay_offline(record)

    gif = os.path.join(VIZ_DIR, f"viz_{algo}.gif")
    strip = os.path.join(VIZ_DIR, f"viz_frames_{algo}.png")
    stats = render_frames(record, gif, strip, skip=skip)
    from visualization.replay import export_sumo_scenario
    cfg = export_sumo_scenario(record, VIZ_DIR, label=algo)
    print(f"[{algo}] gif: {gif} ({stats['gif_frames']} frames, "
          f"{stats['gif_bytes'] / 1e6:.1f} MB); strip: {strip}", flush=True)
    print(f"[{algo}] sumo-gui scenario: {cfg}", flush=True)
    return record


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--algo", default="compare",
                    choices=["ippo", "mappo", "qmix", "fair_mappo",
                             "random", "compare"])
    ap.add_argument("--episodes", type=int, default=120,
                    help="training episodes before the shown greedy episode "
                         "(ignored with --algo random)")
    ap.add_argument("--quick", action="store_true", help="60 training episodes")
    ap.add_argument("--skip", type=int, default=2,
                    help="render every SKIP-th simulation step (default 2)")
    ap.add_argument("--gui", action="store_true",
                    help="watch the replay live in sumo-gui instead of "
                         "headless (requires a desktop)")
    ap.add_argument("--no-sumo", action="store_true",
                    help="render from network geometry without a SUMO binary")
    args = ap.parse_args()

    algos = (["ippo", "fair_mappo"] if args.algo == "compare"
             else [args.algo])
    episodes = 60 if args.quick else args.episodes
    for algo in algos:
        visualize(algo, episodes, use_sumo=not args.no_sumo, skip=args.skip)


if __name__ == "__main__":
    main()
