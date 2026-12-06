"""MAPPOAgent: utilitarian CTDE MAPPO baseline.

Decentralized vectorized actors (BatchedAgentMLP) with a centralized state
critic V_social(s_t); every agent is trained on the *global* reward
r_t = sum_i r_{i,t}.  This maximizes J_social(theta) = sum_i R_i with no
fairness constraint, and therefore converges on utilitarian-trap policies
with high reward inequality (report Table: Gini 0.173, CVR 100%).
"""

from __future__ import annotations

from typing import Dict

import numpy as np
import torch
import torch.nn as nn

from algorithms.base import BaseMARLAgent
from src.networks import BatchedAgentMLP, CentralizedCritic
from src.rollout import compute_gae


class MAPPOAgent(BaseMARLAgent):
    name = "mappo"

    def __init__(self, obs_dim: int, state_dim: int, n_agents: int,
                 device: str = "cpu", seed: int | None = None,
                 hidden_dim: int = 64, critic_hidden_dim: int = 128,
                 lr_actor: float = 3e-4, lr_critic: float = 1e-3,
                 gamma: float = 0.99, gae_lambda: float = 0.95,
                 clip_eps: float = 0.2, entropy_coef: float = 0.01,
                 epochs: int = 6, minibatch_size: int = 512,
                 grad_clip: float = 0.5, **_ignored):
        super().__init__(obs_dim, state_dim, n_agents, device, seed)
        self.actor = BatchedAgentMLP(obs_dim, hidden_dim, 5, n_agents).to(self.device)
        self.critic = CentralizedCritic(state_dim, critic_hidden_dim).to(self.device)
        self.opt_actor = torch.optim.Adam(self.actor.parameters(), lr=lr_actor)
        self.opt_critic = torch.optim.Adam(self.critic.parameters(), lr=lr_critic)
        self.hparams = dict(gamma=gamma, gae_lambda=gae_lambda, clip_eps=clip_eps,
                            entropy_coef=entropy_coef, epochs=epochs,
                            minibatch_size=minibatch_size, grad_clip=grad_clip)
        self._entropy_base = entropy_coef

    # ------------------------------------------------------------------ #
    def set_progress(self, fraction: float) -> None:
        """Anneal the entropy bonus toward the greedy (deployed) policy so
        that training-time constraint violations reflect deployment."""
        self.hparams["entropy_coef"] = self._entropy_base * max(0.1, 1.0 - 0.8 * fraction)

    # ------------------------------------------------------------------ #
    @torch.no_grad()
    def act(self, obs, state, greedy=False):
        x = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
        s = torch.as_tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
        logits = self.actor(x)[0]
        value = self.critic(s)[0]
        if greedy:
            actions = logits.argmax(dim=-1)
            logp = torch.log_softmax(logits, dim=-1).gather(1, actions.unsqueeze(1)).squeeze(1)
        else:
            dist = torch.distributions.Categorical(logits=logits)
            actions = dist.sample()
            logp = dist.log_prob(actions)
        extras = {"values": np.asarray([float(value)], dtype=np.float64)}
        return actions.cpu().numpy(), logp.cpu().numpy(), extras

    # ------------------------------------------------------------------ #
    def _episode_slices(self, done_np: np.ndarray, batch_size: int):
        starts = [0] + (np.where(done_np[:-1] > 0)[0] + 1).tolist()
        return list(zip(starts, starts[1:] + [batch_size]))

    def update(self, batch: Dict[str, torch.Tensor]) -> Dict[str, float]:
        hp = self.hparams
        obs, actions, old_logp = batch["obs"], batch["actions"], batch["logp"]
        grew, values, done = batch["global_rewards"], batch["values"].squeeze(-1), batch["done"]
        B, N = actions.shape

        # GAE on the shared global reward with the centralized critic
        adv = np.zeros(B, dtype=np.float64)
        ret = np.zeros(B, dtype=np.float64)
        val_np = values.cpu().numpy().reshape(B)
        grew_np = grew.cpu().numpy()
        done_np = done.cpu().numpy()
        for s, e in self._episode_slices(done_np, B):
            a, r = compute_gae(grew_np[s:e], val_np[s:e], done_np[s:e],
                               hp["gamma"], hp["gae_lambda"])
            adv[s:e], ret[s:e] = a, r
        adv_t = torch.as_tensor(adv, dtype=torch.float32, device=self.device)
        ret_t = torch.as_tensor(ret, dtype=torch.float32, device=self.device)
        adv_norm = (adv_t - adv_t.mean()) / (adv_t.std() + 1e-8)
        adv_agents = adv_norm.unsqueeze(1).expand(B, N)   # shared advantage

        n_samples = obs.shape[0]  # minibatch over timesteps, all N agents jointly

        stats = {"actor_loss": 0.0, "critic_loss": 0.0, "entropy": 0.0}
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

                v = self.critic(batch["state"][idx])
                critic_loss = nn.functional.mse_loss(v, ret_t[idx])
                self.opt_critic.zero_grad()
                critic_loss.backward()
                nn.utils.clip_grad_norm_(self.critic.parameters(), hp["grad_clip"])
                self.opt_critic.step()

                stats["actor_loss"] += float(actor_loss.detach())
                stats["critic_loss"] += float(critic_loss.detach())
                stats["entropy"] += float(dist.entropy().mean().detach())
                steps += 1
        k = max(1, steps)
        return {key: val / k for key, val in stats.items()}
