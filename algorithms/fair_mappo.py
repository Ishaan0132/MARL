"""FairMAPPOAgent: Lagrangian fairness-constrained MAPPO (the project's
contribution).

Extends utilitarian MAPPO (report Section 4) with:

1.  Dual centralized critics (Figure 5): a Social Welfare critic
    V_social(s_t) and a Fairness Constraint critic V_cost(s_t).
2.  A trajectory fairness monitor: at the end of every rollout episode the
    return vector R_e is evaluated against the CMDP constraint
        G(R_e) <= epsilon      (or J(R_e) >= epsilon for the Jain variant)
    producing a scalar violation C_e = max(0, G_e - epsilon) that is written
    into the cost channel at the terminal step.
3.  Per-agent Lagrangian weighting: the policy-gradient of the Lagrangian
        L(theta, lambda) = J_social(theta) - lambda * max(0, G(theta) - epsilon)
    weights agent i's fairness term by its marginal contribution to
    inequality, dG/dR_i (analytic, translation-safe).  Agents whose returns
    drive the Gini coefficient upwards are penalised; the worst-off agents
    (negative dG/dR_i) are untouched and keep their pure social gradient.
4.  Projected dual ascent on the multiplier:  lambda <- clamp(
    lambda + eta_lambda * mean_violation, 0, lambda_max), i.e. dual ascent
    projected onto the feasible set lambda >= 0 (report Section 4).

Ablation switches: lambda_mode="fixed" (no dual ascent), weighting="equal"
(unweighted CMDP penalty), weighting="relative_excess", constraint metric
"gini" | "jain", and disabling the cost critic.
"""

from __future__ import annotations

from typing import Dict, List

import numpy as np
import torch
import torch.nn as nn

from algorithms.mappo import MAPPOAgent
from src.fairness_metrics import constraint_violation, jains_index, gini_coefficient
from src.networks import DualCentralCritic
from src.rollout import compute_gae


def gini_gradient_weights(returns: np.ndarray) -> np.ndarray:
    """Analytic one-sided partial derivatives dG/dR_i of the translation-safe
    Gini coefficient.

    Without an active shift (min(R) >= 0): G = D / (2 N S) with
    S = sum_i R~_i, D = sum_{a,b} |R~_a - R~_b| and the one-sided derivative
    of |R_i - R_j| at ties taken as +1, giving
        dG/dR_i = (dD_i * S - D) / (2 N S^2),
        dD_i = 2 * sum_{j != i} (+1 if R~_i >= R~_j else -1).

    With an active shift (min(R) < 0) the shift moves with the minimum: an
    agent tied at the minimum keeps the standard formula (the shift is
    pinned by the remaining tied agents), while a *unique* minimiser i has
    R~_i pinned at 0 and every other R~_j shrinking by h under R_i -> R_i + h,
    so  dD_i = -2 (N-1),  dS_i = -(N-1)  and
        dG/dR_i = (N-1) (D - 2 S) / (2 N S^2).

    Returns weights normalised by their mean magnitude, clipped to [-3, 3];
    zero when there is no dispersion.
    """
    r = np.asarray(returns, dtype=np.float64)
    n = r.size
    r_min = float(r.min())
    shifted = r - r_min if r_min < 0.0 else r
    S = float(shifted.sum())
    diff = shifted[:, None] - shifted[None, :]
    D = float(np.abs(diff).sum())
    if S <= 0.0 or D <= 0.0:
        return np.zeros(n)
    dD = 4.0 * (diff >= 0).sum(axis=1) - 2.0 - 2.0 * n  # one-sided, ties -> +1
    w = (dD * S - D) / (2.0 * n * S * S)
    if r_min < 0.0 and int((r == r_min).sum()) == 1:
        i0 = int(np.argmin(r))
        w[i0] = (n - 1.0) * (D - 2.0 * S) / (2.0 * n * S * S)
    scale = float(np.mean(np.abs(w))) + 1e-8
    return np.clip(w / scale, -3.0, 3.0)


class FairMAPPOAgent(MAPPOAgent):
    name = "fair_mappo"

    def __init__(self, obs_dim: int, state_dim: int, n_agents: int,
                 device: str = "cpu", seed: int | None = None,
                 epsilon: float = 0.12, metric: str = "gini",
                 lambda_lr: float = 0.5, lambda_init: float = 0.0,
                 lambda_max: float = 4.0, lambda_mode: str = "adaptive",
                 fixed_lambda: float = 2.0,
                 weighting: str = "gini_gradient",
                 traj_weight: float = 0.15, cost_adv_weight: float = 1.0,
                 use_cost_critic: bool = True, gamma_cost: float = 0.99,
                 lambda_warmup_updates: int = 8,
                 margin: float = 0.85,
                 **kwargs):
        super().__init__(obs_dim, state_dim, n_agents, device, seed, **kwargs)
        self.epsilon = float(epsilon)
        self.metric = metric
        self.lambda_mode = lambda_mode
        self.fixed_lambda = float(fixed_lambda)
        self.lambda_lr = lambda_lr
        self.lambda_max = lambda_max
        self.weighting = weighting
        self.traj_weight = traj_weight
        self.cost_adv_weight = cost_adv_weight
        self.use_cost_critic = use_cost_critic
        self.gamma_cost = gamma_cost
        # deployment safety margin: the dual ascent targets margin * epsilon
        # so the shipped (greedy) policy satisfies the constraint robustly
        # despite per-episode stochasticity
        self.margin = float(margin)
        self.lambda_warmup_updates = int(lambda_warmup_updates)
        self._update_count = 0
        self.lam = float(lambda_init)
        if use_cost_critic:
            self.critic = DualCentralCritic(state_dim).to(self.device)
            # dual critic: social + cost heads share one optimiser
            self.opt_critic = torch.optim.Adam(self.critic.parameters(), lr=1e-3)
        self._pending: List[Dict[str, np.ndarray]] = []
        self._eval_violations: List[float] = []

    # ------------------------------------------------------------------ #
    def register_eval_violation(self, violation: float) -> None:
        """Remember the *signed* constraint value of the deployed (greedy)
        policy, G_eval - epsilon (negative when satisfied), so the dual
        ascent tracks the policy we actually ship."""
        self._eval_violations.append(float(violation))
        self._eval_violations = self._eval_violations[-3:]

    # ------------------------------------------------------------------ #
    def process_episode(self, episode) -> None:
        """Trajectory fairness monitor: violation + per-agent weights.

        Writes a *dense* cost channel: at every step the running partial
        return vector is evaluated against the constraint (the monitor's
        running-inequality signal), with the terminal step carrying the
        full-episode violation.  Dense costs give the fairness critic a
        state-correlated learning signal instead of a single terminal bit.
        """
        returns_vec = episode.returns_vec
        viol = constraint_violation(returns_vec, self.epsilon, self.metric)
        cum = np.cumsum(episode.rewards, axis=0)          # (T, N) partial returns
        if self.metric == "gini":
            partial = np.array([gini_coefficient(cum[t]) for t in range(cum.shape[0])]) \
                - self.epsilon
        else:                                             # jain: J must stay >= eps
            partial = self.epsilon - np.array(
                [jains_index(cum[t]) for t in range(cum.shape[0])])
        episode.cost = np.maximum(partial, 0.0)
        episode.cost[-1] = max(float(episode.cost[-1]), viol)
        if self.metric == "gini":
            signed = gini_coefficient(returns_vec) - self.epsilon
        else:                                             # jain: J must stay >= eps
            signed = self.epsilon - jains_index(returns_vec)
        if self.weighting == "gini_gradient":
            w = gini_gradient_weights(returns_vec)
        elif self.weighting == "relative_excess":
            r = np.asarray(returns_vec, dtype=np.float64)
            w = (r - r.mean()) / (r.std() + 1e-8)
        elif self.weighting == "equal":
            w = np.ones_like(returns_vec, dtype=np.float64)
        else:
            raise ValueError(f"unknown weighting {self.weighting!r}")
        if self.weighting != "equal":
            w = np.clip(w / (np.mean(np.abs(w)) + 1e-8), -3.0, 3.0)
        self._pending.append({"violation": viol, "signed": signed, "weights": w})

    # ------------------------------------------------------------------ #
    def _projected_dual_ascent(self, mean_violation: float) -> None:
        if self.lambda_mode == "fixed":
            self.lam = self.fixed_lambda
            return
        # projected dual ascent onto the feasible set {lambda >= 0, <= lambda_max}
        self.lam = float(np.clip(self.lam + self.lambda_lr * mean_violation,
                                 0.0, self.lambda_max))

    # ------------------------------------------------------------------ #
    def update(self, batch: Dict[str, torch.Tensor]) -> Dict[str, float]:
        hp = self.hparams
        obs, actions, old_logp = batch["obs"], batch["actions"], batch["logp"]
        grew, done = batch["global_rewards"], batch["done"]
        B, N = actions.shape
        n_eps = batch["returns_vec"].shape[0]
        pending = self._pending if len(self._pending) == n_eps else \
            self._pending[-n_eps:] if len(self._pending) > n_eps else \
            self._pending + [self._pending[-1]] * (n_eps - len(self._pending))
        violations = np.array([p["violation"] for p in pending], dtype=np.float64)
        signed = np.array([p["signed"] for p in pending], dtype=np.float64)
        weights = np.stack([p["weights"] for p in pending])   # (E, N)

        # ---- social advantages (GAE on global reward via V_social) ------
        grew_np, done_np = grew.cpu().numpy(), done.cpu().numpy()
        if self.use_cost_critic:
            with torch.no_grad():
                v_soc, v_cost = self.critic(batch["state"])
            val_soc = v_soc.cpu().numpy()
            val_cost = v_cost.cpu().numpy()
        else:
            with torch.no_grad():
                v_soc = self.critic(batch["state"])
            val_soc = v_soc.cpu().numpy()
            val_cost = np.zeros_like(val_soc)
        adv_soc = np.zeros(B); ret_soc = np.zeros(B)
        adv_cost = np.zeros(B); ret_cost = np.zeros(B)
        cost_np = batch["cost"].cpu().numpy()
        for s, e in self._episode_slices(done_np, B):
            a, r = compute_gae(grew_np[s:e], val_soc[s:e], done_np[s:e],
                               hp["gamma"], hp["gae_lambda"])
            adv_soc[s:e], ret_soc[s:e] = a, r
            ac, rc = compute_gae(cost_np[s:e], val_cost[s:e], done_np[s:e],
                                 self.gamma_cost, hp["gae_lambda"])
            adv_cost[s:e], ret_cost[s:e] = ac, rc

        adv_soc_t = torch.as_tensor(adv_soc, dtype=torch.float32, device=self.device)
        ret_soc_t = torch.as_tensor(ret_soc, dtype=torch.float32, device=self.device)
        adv_soc_n = (adv_soc_t - adv_soc_t.mean()) / (adv_soc_t.std() + 1e-8)

        # ---- per-agent fairness advantage (trajectory Lagrangian term) --
        lam = torch.tensor(self.lam, dtype=torch.float32, device=self.device)
        viol_t = torch.as_tensor(violations, dtype=torch.float32, device=self.device)
        w_t = torch.as_tensor(weights, dtype=torch.float32, device=self.device)
        w_step = torch.repeat_interleave(w_t, B // n_eps, dim=0)   # episodes are length-uniform
        viol_step = torch.repeat_interleave(viol_t, B // n_eps, dim=0)
        if self.weighting == "equal":
            w_step = torch.ones_like(w_step)
        w_pos = torch.clamp(w_step, min=0.0)             # progressive taxation
        fair_traj_adv = lam * viol_step.unsqueeze(1) * w_pos * self.traj_weight  # (B, N)

        # ---- cost-critic advantages (modulated by the same weights) -----
        # NOTE: the cost advantage keeps its natural GAE scale so the
        # Lagrangian term grows smoothly with lambda instead of injecting an
        # arbitrarily-scaled penalty (unit-normalising it destabilised the
        # rich agents' service behaviour).
        adv_cost_t = torch.as_tensor(adv_cost, dtype=torch.float32, device=self.device)
        fair_cost_adv = (lam * adv_cost_t.unsqueeze(1) * w_pos * self.cost_adv_weight)

        adv_agents = adv_soc_n.unsqueeze(1).expand(B, N) - fair_traj_adv - fair_cost_adv

        # ---- PPO update on the combined advantage -----------------------
        n_samples = obs.shape[0]  # minibatch over timesteps, all N agents jointly

        stats = {"actor_loss": 0.0, "critic_loss": 0.0, "cost_critic_loss": 0.0,
                 "entropy": 0.0}
        steps = 0
        for _ in range(hp["epochs"]):
            perm = torch.randperm(n_samples, device=self.device)
            for lo in range(0, n_samples, hp["minibatch_size"]):
                idx = perm[lo:lo + hp["minibatch_size"]]
                obs_mb = obs[idx]                    # (m, N, obs_dim)
                logits = self.actor(obs_mb)
                dist = torch.distributions.Categorical(logits=logits)
                new_logp = dist.log_prob(actions[idx])
                ratio = torch.exp(new_logp - old_logp[idx])
                a = adv_agents[idx]
                surr = torch.min(ratio * a,
                                 torch.clamp(ratio, 1 - hp["clip_eps"], 1 + hp["clip_eps"]) * a)
                actor_loss = -surr.mean() - hp["entropy_coef"] * dist.entropy().mean()
                self.opt_actor.zero_grad()
                actor_loss.backward()
                nn.utils.clip_grad_norm_(self.actor.parameters(), hp["grad_clip"])
                self.opt_actor.step()

                s_mb = batch["state"][idx]
                ret_cost_t = torch.as_tensor(ret_cost, dtype=torch.float32,
                                             device=self.device)
                if self.use_cost_critic:
                    v_soc, v_cost = self.critic(s_mb)
                    critic_loss = nn.functional.mse_loss(v_soc, ret_soc_t[idx])
                    cost_loss = nn.functional.mse_loss(v_cost, ret_cost_t[idx])
                    critic_loss = critic_loss + cost_loss
                    stats["cost_critic_loss"] += float(cost_loss.detach())
                else:
                    v_soc = self.critic(s_mb)
                    critic_loss = nn.functional.mse_loss(v_soc, ret_soc_t[idx])
                self.opt_critic.zero_grad()
                critic_loss.backward()
                nn.utils.clip_grad_norm_(self.critic.parameters(), hp["grad_clip"])
                self.opt_critic.step()

                stats["actor_loss"] += float(actor_loss.detach())
                stats["critic_loss"] += float(critic_loss.detach())
                stats["entropy"] += float(dist.entropy().mean().detach())
                steps += 1

        # ---- projected dual ascent on the Lagrange multiplier -----------
        # Classic CMDP primal-dual: lambda ascends on the *signed*
        # constraint value g(theta) - eps_target (positive when breached,
        # negative when satisfied), so lambda both rises under violation
        # and decays when the constraint holds with slack -- it oscillates
        # around the active boundary instead of ratcheting upward.
        # The ascent signal group-balances the rollout (sampling policy)
        # against the greedy deployment policy -- 10 satisfied training
        # episodes would otherwise drown out a violating evaluation -- and
        # targets margin * eps for deployment robustness.
        eps_target = self.margin * self.epsilon
        train_signed = float(np.mean(signed)) if len(signed) else 0.0
        eval_signed = float(np.mean(self._eval_violations)) \
            if self._eval_violations else train_signed
        # the deployed policy is judged against the tightened target
        eval_signed += (1.0 - self.margin) * self.epsilon
        # the constraint binds whenever EITHER the sampling or the deployed
        # policy violates it: random sampling can look fair while the greedy
        # policy collapses into the utilitarian trap (and vice versa)
        mean_signed = max(train_signed, eval_signed)
        prev_lam = self.lam
        self._update_count += 1
        if self._update_count > self.lambda_warmup_updates:
            # let the social objective stabilise before the constraint acts;
            # reacting to violations of an untrained policy misdirects the
            # Lagrangian penalty
            self._projected_dual_ascent(mean_signed)
        self._pending = []
        k = max(1, steps)
        out = {key: val / k for key, val in stats.items()}
        out.update({"lambda": self.lam, "mean_violation": float(violations.mean()),
                    "lambda_delta": self.lam - prev_lam})
        return out

    # ------------------------------------------------------------------ #
    def extra_episode_metrics(self, episode) -> Dict[str, float]:
        return {"lambda": self.lam}
