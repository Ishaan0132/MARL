"""QMIXAgent: Monotonic Value Function Factorisation baseline.

Per-agent Q networks (vectorised BatchedAgentMLP) on local observations are
combined by the monotonic QMIX mixing network into Q_tot trained on the team
reward r_t = sum_i r_{i,t} (Rashid et al., 2018).  Exploration uses
epsilon-greedy with a linear decay schedule; optimisation uses double
Q-learning on a short replay of the most recent batches.
"""

from __future__ import annotations

from collections import deque
from typing import Dict, List

import numpy as np
import torch
import torch.nn as nn

from algorithms.base import BaseMARLAgent
from src.networks import BatchedAgentMLP, QMIXMixer


class QMIXAgent(BaseMARLAgent):
    name = "qmix"

    def __init__(self, obs_dim: int, state_dim: int, n_agents: int,
                 device: str = "cpu", seed: int | None = None,
                 hidden_dim: int = 64, mixing_embed_dim: int = 32,
                 lr: float = 1e-3, gamma: float = 0.99,
                 epsilon_start: float = 0.5, epsilon_end: float = 0.02,
                 epsilon_decay_episodes: int = 120,
                 target_update_tau: float = 0.05,
                 replay_batches: int = 2, grad_clip: float = 5.0,
                 **_ignored):
        super().__init__(obs_dim, state_dim, n_agents, device, seed)
        self.q_net = BatchedAgentMLP(obs_dim, hidden_dim, 5, n_agents).to(self.device)
        self.q_target = BatchedAgentMLP(obs_dim, hidden_dim, 5, n_agents).to(self.device)
        self.q_target.load_state_dict(self.q_net.state_dict())
        self.mixer = QMIXMixer(n_agents, state_dim, mixing_embed_dim).to(self.device)
        self.mixer_target = QMIXMixer(n_agents, state_dim, mixing_embed_dim).to(self.device)
        self.mixer_target.load_state_dict(self.mixer.state_dict())
        self.opt = torch.optim.Adam(list(self.q_net.parameters()) +
                                    list(self.mixer.parameters()), lr=lr)
        self.hparams = dict(gamma=gamma, tau=target_update_tau,
                            replay_batches=replay_batches, grad_clip=grad_clip)
        self.epsilon = epsilon_start
        self.eps_start, self.eps_end, self.eps_decay = (
            epsilon_start, epsilon_end, epsilon_decay_episodes)
        self._episodes_seen = 0
        self._replay: deque = deque(maxlen=replay_batches)

    # ------------------------------------------------------------------ #
    @torch.no_grad()
    def act(self, obs, state, greedy=False):
        x = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
        q = self.q_net(x)[0]                                   # (N, A)
        eps = 0.0 if greedy else self.epsilon
        if self.rng.random() < eps:
            actions = torch.as_tensor(self.rng.integers(0, 5, self.n_agents),
                                      device=self.device)
        else:
            actions = q.argmax(dim=-1)
        logp = torch.zeros(self.n_agents)                      # Q-learning: unused
        return actions.cpu().numpy(), logp.numpy(), {}

    # ------------------------------------------------------------------ #
    def process_episode(self, episode) -> None:
        self._episodes_seen += 1
        frac = min(1.0, self._episodes_seen / max(1, self.eps_decay))
        self.epsilon = self.eps_start + (self.eps_end - self.eps_start) * frac

    # ------------------------------------------------------------------ #
    def update(self, batch: Dict[str, torch.Tensor]) -> Dict[str, float]:
        hp = self.hparams
        self._replay.append({k: batch[k] for k in
                             ("obs", "next_obs", "state", "next_state",
                              "actions", "global_rewards", "done")})
        total_loss, n_batches = 0.0, 0
        gamma = hp["gamma"]
        for rb in self._replay:
            obs, next_obs = rb["obs"], rb["next_obs"]
            state, next_state = rb["state"], rb["next_state"]
            actions, grew, done = rb["actions"], rb["global_rewards"], rb["done"]
            B, N = actions.shape

            q_vals = self.q_net(obs)                            # (B, N, A)
            q_taken = q_vals.gather(2, actions.unsqueeze(2)).squeeze(2)   # (B, N)

            with torch.no_grad():
                next_q_online = self.q_net(next_obs)            # double Q
                next_actions = next_q_online.argmax(dim=2, keepdim=True)
                next_q_target = self.q_target(next_obs)
                next_q_taken = next_q_target.gather(2, next_actions).squeeze(2)
                q_tot_next = self.mixer_target(next_q_taken, next_state)
                target = grew + gamma * (1.0 - done) * q_tot_next

            q_tot = self.mixer(q_taken, state)
            loss = nn.functional.smooth_l1_loss(q_tot, target)
            self.opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(self.q_net.parameters(), hp["grad_clip"])
            nn.utils.clip_grad_norm_(self.mixer.parameters(), hp["grad_clip"])
            self.opt.step()

            # polyak (soft) target updates
            with torch.no_grad():
                tau = hp["tau"]
                for p, pt in zip(self.q_net.parameters(), self.q_target.parameters()):
                    pt.mul_(1 - tau).add_(tau * p)
                for p, pt in zip(self.mixer.parameters(), self.mixer_target.parameters()):
                    pt.mul_(1 - tau).add_(tau * p)

            total_loss += float(loss.detach())
            n_batches += 1
        return {"qmix_loss": total_loss / max(1, n_batches),
                "epsilon": self.epsilon}
