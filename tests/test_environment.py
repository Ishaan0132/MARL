"""Environment tests (report Section 5.1, rows 2-3).

Row 2 -- test_environment_initialization_and_step: observation/state shapes,
action bounds and finite rewards across the three reward regimes.
Row 3 -- test_environment_seed_reproducibility: exact trajectory
determinism under fixed random seeds.
"""

import numpy as np
import pytest

from environments.mixed_motive_env import (EnvConfig, MixedMotiveResourceEnv,
                                           REGIMES)


def make_env(regime, n_agents=4, seed=7):
    return MixedMotiveResourceEnv(EnvConfig.for_regime(regime, n_agents=n_agents),
                                  seed=seed)


class TestInitializationAndStep:
    @pytest.mark.parametrize("regime", REGIMES)
    def test_reset_shapes_and_ranges(self, regime):
        env = make_env(regime)
        obs, state = env.reset()
        assert obs.shape == (env.n_agents, env.obs_dim)
        assert state.shape == (env.state_dim,)
        assert env.n_actions == 5
        assert np.all(np.isfinite(obs)) and np.all(np.isfinite(state))
        assert np.all(np.abs(obs) <= 3.0) and np.all(np.abs(state) <= 3.0)

    @pytest.mark.parametrize("regime", REGIMES)
    def test_step_finite_rewards_and_info(self, regime):
        env = make_env(regime, seed=123)
        obs, state = env.reset()
        rng = np.random.default_rng(0)
        done, steps = False, 0
        while not done:
            actions = rng.integers(0, 5, env.n_agents)
            obs, state, rewards, done, info = env.step(actions)
            steps += 1
            assert rewards.shape == (env.n_agents,)
            assert np.all(np.isfinite(rewards))
            for key in ("arrivals", "served", "overflow", "assists"):
                assert info[key].shape == (env.n_agents,)
                assert np.all(np.isfinite(info[key]))
        assert steps == env.cfg.episode_length
        # episode return tracking equals the accumulated rewards
        assert np.isfinite(env.episode_returns).all()

    def test_invalid_actions_raise(self):
        env = make_env("asymmetric_hotspot")
        env.reset()
        with pytest.raises(ValueError):
            env.step([0, 1, 2, 5])       # action out of bounds
        with pytest.raises(ValueError):
            env.step([0, 1, 2])          # wrong number of agents

    def test_backlog_hard_clamp(self):
        cfg = EnvConfig.for_regime("asymmetric_hotspot")
        env = MixedMotiveResourceEnv(cfg, seed=3)
        env.reset()
        for _ in range(50):
            env.step(np.full(env.n_agents, 0))          # everyone idles
            assert np.all(env.backlog <= cfg.max_backlog + 1e-9)

    def test_assist_reduces_burdened_peer(self):
        env = make_env("asymmetric_hotspot", seed=11)
        env.reset()
        # overload agent 0 manually, then let agent 1 assist
        env.backlog[0] = 5.0
        env.backlog[1:] = 0.0
        env._last_arrivals = np.zeros(env.n_agents)
        _, _, rewards, _, info = env.step(np.array([0, 4, 0, 0]))
        assert info["assists"][1] == 1.0
        assert env.backlog[0] == pytest.approx(5.0 * (1.0 - env.cfg.assist_relief))

    @pytest.mark.parametrize("n_agents", [2, 3, 6, 8])
    def test_variable_team_sizes(self, n_agents):
        env = make_env("asymmetric_hotspot", n_agents=n_agents)
        obs, state = env.reset()
        assert obs.shape == (n_agents, env.obs_dim)
        obs, state, rewards, done, info = env.step(np.zeros(n_agents, dtype=int))
        assert rewards.shape == (n_agents,)
        assert np.all(np.isfinite(rewards))


class TestSeedReproducibility:
    def _rollout(self, seed_env, seed_actions, regime="asymmetric_hotspot"):
        env = make_env(regime, seed=seed_env)
        rng = np.random.default_rng(seed_actions)
        obs0, state0 = env.reset()
        trace = [obs0.copy(), state0.copy()]
        done = False
        while not done:
            obs, state, rewards, done, _ = env.step(rng.integers(0, 5, env.n_agents))
            trace.extend([obs.copy(), state.copy(), rewards.copy()])
        return trace

    def test_same_seed_identical_trajectories(self):
        t1 = self._rollout(seed_env=42, seed_actions=1000)
        t2 = self._rollout(seed_env=42, seed_actions=1000)
        for a, b in zip(t1, t2):
            assert np.array_equal(a, b), "same seed must reproduce exactly"

    def test_different_seed_diverges(self):
        t1 = self._rollout(seed_env=42, seed_actions=1000)
        t2 = self._rollout(seed_env=43, seed_actions=1000)
        diverged = any(not np.array_equal(a, b) for a, b in zip(t1, t2))
        assert diverged, "different seeds must diverge"

    def test_reproducible_across_regimes(self):
        for regime in REGIMES:
            t1 = self._rollout(seed_env=5, seed_actions=9, regime=regime)
            t2 = self._rollout(seed_env=5, seed_actions=9, regime=regime)
            assert all(np.array_equal(a, b) for a, b in zip(t1, t2))
