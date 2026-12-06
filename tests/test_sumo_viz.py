"""SUMO visualization tests (skippable without a SUMO binary for the live
TraCI part; the offline geometry path needs only pure-python sumolib)."""

from __future__ import annotations

import os
import shutil
import xml.etree.ElementTree as ET

import pytest

from environments.mixed_motive_env import EnvConfig, MixedMotiveResourceEnv
from visualization.replay import (record_episode, replay_offline,
                                  replay_in_sumo)
from visualization.render import render_frames
from visualization.sumo_network import build_network, load_net

T_SHORT = 12


class RandomPolicyAgent:
    """Uniform random policy for pipeline tests (mirrors the CLI stub)."""

    name = "random"

    def __init__(self, n_agents, n_actions, seed=0):
        self.n_agents = n_agents
        self.n_actions = n_actions
        self.rng = __import__("numpy").random.default_rng(seed)
        self.lam = 0.0

    def act(self, obs, state, greedy: bool = False):
        import numpy as np
        actions = self.rng.integers(0, self.n_actions, size=self.n_agents)
        return actions, np.zeros(self.n_agents), {}

    def set_progress(self, fraction: float) -> None:
        pass


@pytest.fixture(scope="module")
def short_record():
    build_network()
    env = MixedMotiveResourceEnv(EnvConfig(episode_length=T_SHORT), seed=1)
    agent = RandomPolicyAgent(env.n_agents, env.n_actions, seed=2)
    return record_episode(env, agent)


def test_network_asset():
    net = load_net()
    assert len(net.getEdges()) == 12          # 4 arms x (in, cin, cout)
    assert len(net.getNodes()) == 9           # hub + 4 zones + 4 feeders


def test_offline_replay(short_record, tmp_path):
    rec = replay_offline(short_record)
    assert len(rec["frames"]) == T_SHORT
    for f in rec["frames"]:
        kinds = {v["kind"] for v in f["vehicles"]}
        assert "marker" in kinds                       # 4 zone markers
        assert sum(v["kind"] == "marker" for v in f["vehicles"]) == 4
        assert "demand" in kinds or f["state"]["t"] == 0
    # state panel carries the fairness readouts
    last = rec["frames"][-1]["state"]
    assert {"social_welfare", "gini", "lambda", "backlog"} <= set(last)


def test_scenario_export(short_record, tmp_path):
    rec = replay_offline(short_record)
    from visualization.replay import export_sumo_scenario
    cfg = export_sumo_scenario(rec, str(tmp_path), label="test")
    assert os.path.exists(cfg)
    root = ET.parse(cfg).getroot()
    routes = root.find("route-files").get("value")
    rroot = ET.parse(routes).getroot()
    vehs = rroot.findall("vehicle")
    assert len(vehs) >= 4 + 4                          # markers + some demand
    departs = [float(v.get("depart")) for v in vehs]
    assert departs == sorted(departs)                  # sumo-sorted requirement


def test_render_gif(short_record, tmp_path):
    rec = replay_offline(short_record)
    gif = str(tmp_path / "v.gif")
    strip = str(tmp_path / "strip.png")
    stats = render_frames(rec, gif, strip, skip=4, dpi=70)
    assert stats["gif_frames"] == 3                    # 12 steps / skip 4
    assert os.path.getsize(gif) > 10_000
    from PIL import Image
    assert getattr(Image.open(gif), "n_frames", 1) == 3


def test_traci_replay(short_record, tmp_path):
    pytest.importorskip("traci")
    if shutil.which("sumo") is None and not os.environ.get("SUMO_HOME"):
        pytest.skip("SUMO binary not installed")
    rec = replay_in_sumo(dict(short_record), work_dir=str(tmp_path))
    assert len(rec["frames"]) == T_SHORT
    assert all(len(f["vehicles"]) >= 4 for f in rec["frames"])
    # markers must be recoloured by action: collect marker colours over frames
    acts = {f["state"]["t"]: {v["zone"]: v["action"] for v in f["vehicles"]
                              if v["kind"] == "marker"} for f in rec["frames"]}
    assert len(acts) == T_SHORT
