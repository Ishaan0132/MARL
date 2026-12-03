"""Neural network architectures for the MARL algorithms.

``BatchedAgentMLP`` implements N *independent* per-agent MLPs whose forward
passes are vectorised into a single batched matrix multiplication.  This is
the "decentralized vectorized actor" of the report's Fair-MAPPO architecture
(Figure 5): each agent keeps its own parameters, yet all N agents are
evaluated with one einsum instead of N separate network calls, which keeps
CPU training in the seconds-per-hundred-episodes range.

``CentralizedCritic`` is the CTDE global-state critic; ``DualCentralCritic``
carries the two heads of Fair-MAPPO: a Social Welfare critic V_social(s_t)
and a Fairness Constraint critic V_cost(s_t).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class BatchedAgentMLP(nn.Module):
    """N independent 2-layer MLPs executed as one batched computation.

    Parameters are stored as (N, in, out) tensors; the forward pass uses
    einsum so a batch of B timesteps for all N agents is processed at once:
        input  (B, N, in_dim)  ->  output (B, N, out_dim)
    """

    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int, n_agents: int):
        super().__init__()
        self.n_agents = n_agents
        self.W1 = nn.Parameter(torch.empty(n_agents, in_dim, hidden_dim))
        self.b1 = nn.Parameter(torch.zeros(n_agents, hidden_dim))
        self.W2 = nn.Parameter(torch.empty(n_agents, hidden_dim, out_dim))
        self.b2 = nn.Parameter(torch.zeros(n_agents, out_dim))
        for n in range(n_agents):
            nn.init.orthogonal_(self.W1.data[n], gain=torch.sqrt(torch.tensor(2.0)))
            nn.init.orthogonal_(self.W2.data[n], gain=0.01)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, N, in_dim) -> hidden (B, N, hidden) -> out (B, N, out_dim)
        h = torch.tanh(torch.einsum("bni,nih->bnh", x, self.W1) + self.b1)
        return torch.einsum("bnh,nho->bno", h, self.W2) + self.b2


class CentralizedCritic(nn.Module):
    """Standard centralized value critic V(state) -> scalar."""

    def __init__(self, state_dim: int, hidden_dim: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim), nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim), nn.Tanh(),
            nn.Linear(hidden_dim, 1),
        )
        for m in self.net:
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=torch.sqrt(torch.tensor(2.0)))
                nn.init.zeros_(m.bias)
        nn.init.orthogonal_(self.net[-1].weight, gain=0.01)

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        return self.net(state).squeeze(-1)


class DualCentralCritic(nn.Module):
    """Fair-MAPPO dual centralized critic (report Figure 5).

    Head 1: Social Welfare critic  V_social(s_t)  -> scalar
    Head 2: Fairness Constraint critic V_cost(s_t) -> scalar
    """

    def __init__(self, state_dim: int, hidden_dim: int = 128):
        super().__init__()
        self.trunk = nn.Sequential(
            nn.Linear(state_dim, hidden_dim), nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim), nn.Tanh(),
        )
        self.social_head = nn.Linear(hidden_dim, 1)
        self.cost_head = nn.Linear(hidden_dim, 1)
        for head in (self.social_head, self.cost_head):
            nn.init.orthogonal_(head.weight, gain=0.01)
            nn.init.zeros_(head.bias)

    def forward(self, state: torch.Tensor):
        h = self.trunk(state)
        return self.social_head(h).squeeze(-1), self.cost_head(h).squeeze(-1)


class QMIXMixer(nn.Module):
    """Monotonic value-function factorisation network (Rashid et al., 2018).

    Q_tot = w_2^T ELU(w_1 * Q + b_1) + b_2 with w_1, w_2, b_1 produced by
    absolute-value hypernetworks of the global state, guaranteeing
    dQ_tot/dQ_i >= 0 (monotonicity).
    """

    def __init__(self, n_agents: int, state_dim: int, mixing_embed_dim: int = 32):
        super().__init__()
        self.n_agents = n_agents
        self.embed = mixing_embed_dim
        self.hyper_w1 = nn.Sequential(nn.Linear(state_dim, 64), nn.ReLU(),
                                      nn.Linear(64, n_agents * mixing_embed_dim))
        self.hyper_w2 = nn.Sequential(nn.Linear(state_dim, 64), nn.ReLU(),
                                      nn.Linear(64, mixing_embed_dim))
        self.hyper_b1 = nn.Linear(state_dim, n_agents * mixing_embed_dim)
        self.hyper_b2 = nn.Sequential(nn.Linear(state_dim, mixing_embed_dim),
                                      nn.ReLU(), nn.Linear(mixing_embed_dim, 1))

    def forward(self, agent_qs: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
        # agent_qs: (B, N) individual Q-values; state: (B, state_dim)
        b = agent_qs.shape[0]
        w1 = self.hyper_w1(state).abs().view(b, self.n_agents, self.embed)
        b1 = self.hyper_b1(state).view(b, self.n_agents, self.embed)
        hidden = F.elu(torch.einsum("bn,bnh->bh", agent_qs, w1) + b1.sum(dim=1))
        w2 = self.hyper_w2(state).abs().view(b, self.embed)
        b2 = self.hyper_b2(state)
        return (hidden * w2).sum(dim=1) + b2.squeeze(-1)
