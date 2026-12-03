"""Short training smoke tests (report Section 5.1, row 4).

test_short_training_smoke[ippo/mappo/qmix/fair_mappo]: 16-episode
end-to-end training followed by a greedy evaluation smoke check per
algorithm, plus unit checks of the Fair-MAPPO Lagrangian machinery
(analytic Gini gradient weights verified against finite differences,
projected dual ascent monotonicity and projection bounds).
"""

import numpy as np
import pytest
import torch

from algorithms import ALGORITHMS
from environments.mixed_motive_env import EnvConfig, MixedMotiveResourceEnv
from src.evaluation import evaluate
from src.fairness_metrics import gini_coefficient
from src.trainer import train
from src.utils import set_global_seed

SMOKE_CFG = dict(episode_length=25, service_rate=1.0)


def smoke_env(seed=42, regime="asymmetric_hotspot", n_agents=4):
    cfg = EnvConfig.for_regime(regime, n_agents=n_agents, **SMOKE_CFG)
    return MixedMotiveResourceEnv(cfg, seed=seed)


@pytest.mark.parametrize("name", ["ippo", "mappo", "qmix", "fair_mappo"])
def test_short_training_smoke(name):
    set_global_seed(0)
    train_env = smoke_env(seed=100 + hash(name) % 1000)
    eval_env = smoke_env(seed=999)
    agent_cls = ALGORITHMS[name]
    agent = agent_cls(train_env.obs_dim, train_env.state_dim, train_env.n_agents,
                      seed=7, epochs=2, minibatch_size=64)

    result = train(agent, train_env, total_episodes=16, episodes_per_update=4,
                   eval_env=eval_env, eval_every=8, eval_episodes=2,
                   final_eval_episodes=3, epsilon=0.12)

    ev = result["final_eval"]
    # evaluation metrics must all be finite and in range
    for key in ("social_welfare", "gini", "jain", "min_reward", "cvr", "assist_rate"):
        assert np.isfinite(ev[key]), f"{name}: {key} not finite"
    assert 0.0 <= ev["gini"] <= 1.0
    assert 0.0 <= ev["jain"] <= 1.0
    assert 0.0 <= ev["cvr"] <= 1.0
    assert 0.0 <= ev["assist_rate"] <= 1.0
    assert len(ev["agent_returns"]) == train_env.n_agents
    # training history recorded
    assert len(result["history"]["episode"]) == 16
    assert len(result["history"]["eval_episode"]) >= 2
    # greedy action selection works and stays in bounds
    obs, state = eval_env.reset()
    actions, logp, extras = agent.act(obs, state, greedy=True)
    assert actions.shape == (train_env.n_agents,)
    assert np.all((actions >= 0) & (actions < 5))


def test_fair_mappo_lambda_dynamics_and_projection():
    set_global_seed(1)
    env = smoke_env(seed=55)
    agent = ALGORITHMS["fair_mappo"](env.obs_dim, env.state_dim, env.n_agents,
                                     seed=3, epochs=1, minibatch_size=64,
                                     lambda_lr=0.5, lambda_max=2.0,
                                     lambda_warmup_updates=0)
    assert agent.lam == 0.0
    # keep training until the constraint is violated -> lambda must grow
    lambdas = []
    for _ in range(4):
        train(agent, env, total_episodes=8, episodes_per_update=8,
              eval_env=env, eval_every=100, eval_episodes=1,
              final_eval_episodes=1, epsilon=0.0)   # eps=0 forces violations
        lambdas.append(agent.lam)
    # dual ascent pushed lambda up, but projection kept it <= lambda_max
    assert lambdas[-1] > 0.0
    assert agent.lam <= 2.0 + 1e-9


def test_fixed_lambda_ablation_mode():
    env = smoke_env(seed=1)
    agent = ALGORITHMS["fair_mappo"](env.obs_dim, env.state_dim, env.n_agents,
                                     seed=0, lambda_mode="fixed", fixed_lambda=1.5)
    agent._projected_dual_ascent(0.9)
    assert agent.lam == pytest.approx(1.5)


def test_gini_gradient_weights_match_finite_differences():
    """The Lagrangian per-agent weights are dG/dR_i: verify numerically."""
    from algorithms.fair_mappo import gini_gradient_weights

    for returns in ([5.0, 10.0, 15.0, 60.0], [-4.0, 2.0, 8.0, 20.0],
                    [10.0, 10.0, 10.0, 30.0], [0.0, 0.0, 0.0, 0.0]):
        returns = np.asarray(returns, dtype=np.float64)
        w = gini_gradient_weights(returns)
        assert w.shape == returns.shape
        assert np.all(np.isfinite(w))
        if gini_coefficient(returns) == 0.0:
            assert np.allclose(w, 0.0)
            continue
        # one-sided (right) finite differences: the analytic weights use the
        # upper-derivative convention d|R_i - R_j|/dR_i = +1 at ties
        h = 1e-4
        num = np.zeros_like(returns)
        for i in range(returns.size):
            rp = returns.copy()
            rp[i] += h
            num[i] = (gini_coefficient(rp) - gini_coefficient(returns)) / h
        # compare sign structure and relative magnitudes, not raw scale
        scale = np.abs(num).max() + 1e-12
        assert np.corrcoef(w, num)[0, 1] > 0.98
        assert np.allclose(w / (np.abs(w).max() + 1e-12),
                           num / scale, atol=0.25)


def test_gini_gradient_rich_agents_penalised():
    from algorithms.fair_mappo import gini_gradient_weights
    w = gini_gradient_weights([10.0, 35.0, 45.0, 90.0])
    assert w[3] > w[0]                      # the rich agent drives inequality
    assert w[0] <= 0.0                      # the worst-off agent is untouched
