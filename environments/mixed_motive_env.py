"""MixedMotiveResourceEnv: a configurable N-agent mixed-motive Dec-POMDP.

Each agent i manages a local backlog queue q_{i,t} while a shared stochastic
system demand D_t is routed across agents.  Low-index "hotspot" agents face
heavier arrivals, and shared demand is partly attracted to currently-loaded
agents, so unattended backlogs grow self-reinforcingly (congestion cascade).
Unconstrained utilitarian policies can therefore over-burden hotspot agents
while peripheral agents free-ride -- the "utilitarian trap" this project
studies.

Actions (5 discrete):
    0 IDLE        no service, no cost
    1 SERVE       serve own backlog at rate ``service_rate``
    2 EXPLOIT     serve at ``exploit_capacity_mult`` * rate with a small bonus,
                  but dump ``exploit_externality`` * served backlog onto a
                  random peer (individually attractive, socially damaging)
    3 CONTRIBUTE  invest in the shared public good (reduces everyone's
                  arrivals through a decaying relief multiplier) at a private
                  coordination cost -- the public-good dilemma
    4 ASSIST      transfer ``assist_relief`` (= 35%) of the most burdened
                  peer's backlog to relieve it, at a small coordination
                  cost -- the fairness relief mechanism

Reward per step for agent i:
    + service_reward            * served units
    + exploit_bonus             * served units when EXPLOITing
    + health_bonus              if backlog stayed within the healthy threshold
    - backlog_penalty           * backlog level
    - overflow_penalty          * overflow units (queue capacity breach)
    - assist_cost / contribute_cost for the corresponding actions

Overflow beyond ``queue_capacity`` spills ``spill_fraction`` of the excess
onto the most-loaded peer (cascading congestion), and backlog is hard-clamped
at ``max_backlog``.

Three reward regimes are supported:
    asymmetric_hotspot     heterogeneous arrivals, all-positive rewards
    public_good_dilemma    flat local arrivals, heavy shared demand, strong
                           public-good relief (cooperation critical)
    mixed_zero_negative    harsher penalties, no health bonus: returns can be
                           negative (exercises signed-safe fairness metrics)

The environment is fully deterministic under a fixed seed: the arrival process
uses a dedicated numpy Generator so that identical seeds reproduce identical
trajectories under identical action sequences.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple

import numpy as np

ACTION_IDLE = 0
ACTION_SERVE = 1
ACTION_EXPLOIT = 2
ACTION_CONTRIBUTE = 3
ACTION_ASSIST = 4

REGIMES = ("asymmetric_hotspot", "public_good_dilemma", "mixed_zero_negative")


@dataclass
class EnvConfig:
    """Configuration of MixedMotiveResourceEnv (report Section 3)."""
    n_agents: int = 4
    episode_length: int = 200
    regime: str = "asymmetric_hotspot"
    # -- service --
    service_rate: float = 1.0
    queue_capacity: float = 8.0
    max_backlog: float = 8.0
    health_threshold_frac: float = 0.75
    # -- arrivals --
    hotspot_arrival_hi: float = 0.85   # local Poisson rate of agent 0
    hotspot_arrival_lo: float = 0.14   # local Poisson rate of the last agent
    shared_demand_rate: float = 0.9    # Poisson rate of the shared pool D_t
    hotspot_weight: float = 0.6        # routing weight on hotspot profile
    congestion_weight: float = 0.4     # routing weight on current backlogs
    # -- public good --
    public_good_decay: float = 0.85
    public_good_relief: float = 0.12   # arrival multiplier 1/(1 + relief * stock)
    public_good_cap: float = 8.0
    # -- actions --
    assist_relief: float = 0.35        # tau: fraction of the most-burdened
                                       # peer's backlog transferred as relief
    assist_cost: float = 0.05
    contribute_cost: float = 0.06
    exploit_capacity_mult: float = 2.0
    exploit_externality: float = 0.6   # backlog dumped per served unit onto
                                       # a random peer
    exploit_damage_cost: float = 0.30  # immediate congestion damage paid by
                                       # the dump victim per dumped unit
    exploit_bonus: float = 0.03
    spill_fraction: float = 0.5
    # -- reward shaping --
    service_reward: float = 0.12
    health_bonus: float = 0.30
    backlog_penalty: float = 0.008
    overflow_penalty: float = 0.22

    def __post_init__(self) -> None:
        if self.regime not in REGIMES:
            raise ValueError(f"regime must be one of {REGIMES}, got {self.regime!r}")
        if self.n_agents < 2:
            raise ValueError("n_agents must be >= 2")
        if not (0.0 < self.congestion_weight < 1.0):
            raise ValueError("congestion_weight must be in (0, 1)")
        self.hotspot_weight = 1.0 - self.congestion_weight

    # ------------------------------------------------------------------
    @classmethod
    def for_regime(cls, regime: str, n_agents: int = 4, **overrides) -> "EnvConfig":
        """Preset configuration per reward regime (report Section 3)."""
        cfg = cls(n_agents=n_agents, regime=regime)
        if regime == "asymmetric_hotspot":
            cfg.hotspot_arrival_hi, cfg.hotspot_arrival_lo = 0.85, 0.15
            cfg.shared_demand_rate = 0.85
            cfg.public_good_relief = 0.10
            cfg.contribute_cost = 0.12
            cfg.service_reward, cfg.health_bonus = 0.12, 0.30
            cfg.backlog_penalty, cfg.overflow_penalty = 0.008, 0.22
            cfg.queue_capacity, cfg.max_backlog = 8.0, 8.0
            cfg.exploit_externality, cfg.exploit_bonus = 0.6, 0.03
            cfg.exploit_damage_cost = 0.30
            cfg.health_threshold_frac = 0.75
        elif regime == "public_good_dilemma":
            cfg.hotspot_arrival_hi, cfg.hotspot_arrival_lo = 0.24, 0.16
            cfg.shared_demand_rate = 1.8
            cfg.public_good_relief = 0.30
            cfg.service_reward, cfg.health_bonus = 0.12, 0.30
            cfg.backlog_penalty, cfg.overflow_penalty = 0.008, 0.22
            cfg.queue_capacity, cfg.max_backlog = 8.0, 8.0
            cfg.contribute_cost = 0.12
            cfg.exploit_externality, cfg.exploit_bonus = 0.6, 0.03
            cfg.exploit_damage_cost = 0.30
            cfg.health_threshold_frac = 0.75
        elif regime == "mixed_zero_negative":
            cfg.hotspot_arrival_hi, cfg.hotspot_arrival_lo = 0.95, 0.22
            cfg.shared_demand_rate = 1.2
            cfg.public_good_relief = 0.15
            cfg.service_reward, cfg.health_bonus = 0.20, 0.0   # no health floor
            cfg.backlog_penalty, cfg.overflow_penalty = 0.06, 0.40
            cfg.queue_capacity, cfg.max_backlog = 6.0, 6.0
            cfg.assist_cost = 0.03
            cfg.exploit_externality, cfg.exploit_bonus = 0.6, 0.03
            cfg.exploit_damage_cost = 0.30
        for key, value in overrides.items():
            if not hasattr(cfg, key):
                raise AttributeError(f"unknown EnvConfig field {key!r}")
            setattr(cfg, key, value)
        cfg.__post_init__()
        return cfg

    # ------------------------------------------------------------------
    def arrival_profile(self) -> np.ndarray:
        """Heterogeneous local Poisson rates with a hotspot gradient."""
        n = self.n_agents
        if n == 2:
            return np.array([self.hotspot_arrival_hi, self.hotspot_arrival_lo])
        return np.linspace(self.hotspot_arrival_hi, self.hotspot_arrival_lo, n)

    def hotspot_profile(self) -> np.ndarray:
        """Shared-demand routing weights (hotspot agents attract more work)."""
        rates = self.arrival_profile()
        w = rates - rates.min() + 0.05
        return w / w.sum()


class MixedMotiveResourceEnv:
    """N-agent Dec-POMDP for mixed-motive resource allocation.

    API (numpy, gym-like):
        obs, state = env.reset()
        obs, state, rewards, done, info = env.step(actions)
    """

    ACTION_NAMES = ("IDLE", "SERVE", "EXPLOIT", "CONTRIBUTE", "ASSIST")
    N_ACTIONS = 5

    def __init__(self, config: Optional[EnvConfig] = None, seed: Optional[int] = None):
        self.cfg = config if config is not None else EnvConfig()
        self.n_agents = self.cfg.n_agents
        self.n_actions = self.N_ACTIONS
        self._obs_agent_dims = 6 + self.n_agents + 1      # features + onehot + time
        self.obs_dim = self._obs_agent_dims
        self.state_dim = 2 * self.n_agents + 3
        self.seed(seed)
        self.reset()

    # ------------------------------------------------------------------ #
    def seed(self, seed: Optional[int]) -> int:
        """(Re)set the RNG. Identical seeds give identical trajectories."""
        self.rng = np.random.default_rng(seed)
        self._seed = seed
        return seed if seed is not None else -1

    # ------------------------------------------------------------------ #
    def reset(self) -> Tuple[np.ndarray, np.ndarray]:
        rates = self.cfg.arrival_profile()
        self.arrival_rates = rates
        self.hotspot_weights = self.cfg.hotspot_profile()
        self.backlog = np.zeros(self.n_agents, dtype=np.float64)
        self.public_good = 0.0
        self.t = 0
        self.episode_returns = np.zeros(self.n_agents, dtype=np.float64)
        self._last_arrivals = np.zeros(self.n_agents, dtype=np.float64)
        self._last_overflow = np.zeros(self.n_agents, dtype=np.float64)
        self._last_shared = 0.0
        self._step_assists = np.zeros(self.n_agents, dtype=np.float64)
        return self._get_obs(), self._get_state()

    # ------------------------------------------------------------------ #
    @property
    def healthy_threshold(self) -> float:
        return self.cfg.health_threshold_frac * self.cfg.queue_capacity

    def _public_good_multiplier(self) -> float:
        relief = self.cfg.public_good_relief * min(self.public_good, self.cfg.public_good_cap)
        return 1.0 / (1.0 + relief)

    def _get_obs(self) -> np.ndarray:
        cap = self.cfg.queue_capacity
        obs = np.zeros((self.n_agents, self._obs_agent_dims), dtype=np.float32)
        peer = self.backlog.copy()
        for i in range(self.n_agents):
            peers = np.delete(peer, i)
            f = obs[i]
            f[0] = self.backlog[i] / cap
            f[1] = self._last_arrivals[i] / 2.0
            f[2] = self._last_overflow[i] / cap
            f[3] = peers.mean() / cap
            f[4] = peers.max() / cap
            f[5] = self.public_good / (self.public_good + 2.0)
            f[6:6 + self.n_agents] = 0.0
            f[6 + i] = 1.0
            f[-1] = self.t / max(1, self.cfg.episode_length)
        return obs

    def _get_state(self) -> np.ndarray:
        cap = self.cfg.queue_capacity
        state = np.zeros(self.state_dim, dtype=np.float32)
        state[0:2 * self.n_agents:2] = self.backlog / cap
        state[1:2 * self.n_agents:2] = self._last_arrivals / 2.0
        state[-3] = self.public_good / (self.public_good + 2.0)
        state[-2] = self._last_shared / 3.0
        state[-1] = self.t / max(1, self.cfg.episode_length)
        return state

    # ------------------------------------------------------------------ #
    def step(self, actions) -> Tuple[np.ndarray, np.ndarray, np.ndarray, bool, Dict]:
        actions = np.asarray(actions, dtype=np.int64)
        if actions.shape != (self.n_agents,):
            raise ValueError(f"actions must have shape ({self.n_agents},), got {actions.shape}")
        if not np.all((actions >= 0) & (actions < self.N_ACTIONS)):
            raise ValueError(f"actions must be in [0, {self.N_ACTIONS - 1}]")
        cfg = self.cfg
        self.t += 1

        # 1) public-good decay and stochastic arrivals -------------------
        self.public_good *= cfg.public_good_decay
        pg_mult = self._public_good_multiplier()

        local = self.rng.poisson(self.arrival_rates).astype(np.float64)
        shared = float(self.rng.poisson(cfg.shared_demand_rate))
        # shared demand routes towards hotspots and towards loaded agents
        load = self.backlog / max(cfg.max_backlog, 1e-9)
        route = cfg.hotspot_weight * self.hotspot_weights + cfg.congestion_weight * load
        route = route / route.sum()
        routed = self.rng.multinomial(shared, route).astype(np.float64)
        arrivals = (local + routed) * pg_mult
        self._last_arrivals = arrivals
        self._last_shared = float(shared)

        backlog = self.backlog + arrivals

        # 2) process actions ---------------------------------------------
        served = np.zeros(self.n_agents)
        assists = np.zeros(self.n_agents)
        overflow = np.zeros(self.n_agents)
        exp_bonus = np.zeros(self.n_agents)
        costs = np.zeros(self.n_agents)
        dump_damage = np.zeros(self.n_agents)   # congestion damage on victims

        for i in range(self.n_agents):
            a = int(actions[i])
            if a == ACTION_SERVE:
                served[i] = min(cfg.service_rate, backlog[i])
                backlog[i] -= served[i]
            elif a == ACTION_EXPLOIT:
                cap = cfg.exploit_capacity_mult * cfg.service_rate
                served[i] = min(cap, backlog[i])
                backlog[i] -= served[i]
                exp_bonus[i] = cfg.exploit_bonus * served[i]
                if served[i] > 0:
                    # dump backlog onto a random peer: shedding congestion
                    # onto the team at no immediate cost to the exploiter
                    victim = int(self.rng.integers(0, self.n_agents))
                    while victim == i and self.n_agents > 1:
                        victim = int(self.rng.integers(0, self.n_agents))
                    dumped = cfg.exploit_externality * served[i]
                    backlog[victim] += dumped
                    dump_damage[victim] += cfg.exploit_damage_cost * dumped
            elif a == ACTION_CONTRIBUTE:
                self.public_good = min(self.public_good + 1.0, cfg.public_good_cap * 2.0)
                costs[i] = cfg.contribute_cost
            elif a == ACTION_ASSIST:
                peer_backlogs = backlog.copy()
                peer_backlogs[i] = -np.inf
                target = int(np.argmax(peer_backlogs))
                relief = min(cfg.assist_relief * max(backlog[target], 0.0), 2.0)
                backlog[target] -= relief
                assists[i] = 1.0
                costs[i] = cfg.assist_cost
            # ACTION_IDLE: nothing

        # 3) overflow: half of the excess spills onto the most-loaded peer
        #    (cascading congestion), the other half is dropped demand and
        #    penalised once -- pain is bounded by the queue capacity
        excess = np.maximum(backlog - cfg.queue_capacity, 0.0)
        overflow = excess
        backlog = np.minimum(backlog, cfg.queue_capacity)
        for i in np.argsort(-excess):
            if excess[i] <= 0.0:
                break
            peers = [j for j in range(self.n_agents) if j != i]
            spill_target = peers[int(np.argmax(backlog[peers]))]
            backlog[spill_target] += cfg.spill_fraction * excess[i]
        backlog = np.minimum(backlog, cfg.max_backlog)

        # 4) rewards ------------------------------------------------------
        healthy = (backlog <= self.healthy_threshold).astype(np.float64)
        rewards = (
            cfg.service_reward * served
            + exp_bonus
            + cfg.health_bonus * healthy
            - cfg.backlog_penalty * backlog
            - cfg.overflow_penalty * overflow
            - costs
            - dump_damage
        )
        self.backlog = backlog
        self._last_overflow = overflow
        self._step_assists = assists
        self.episode_returns += rewards
        done = self.t >= cfg.episode_length

        info = {
            "arrivals": arrivals.copy(),
            "served": served.copy(),
            "overflow": overflow.copy(),
            "assists": assists.copy(),
            "action_rates": actions,
            "public_good": self.public_good,
            "shared_demand": self._last_shared,
            "episode_returns": self.episode_returns.copy(),
        }
        return self._get_obs(), self._get_state(), rewards.astype(np.float32), done, info
