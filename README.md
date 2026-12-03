# Constrained MARL for Pareto-Optimal & Egalitarian Policy Synthesis

Implementation of **Project Synopsis 2 — Constrained Multi-Agent Systems**:
*Constrained Multi-Agent Reinforcement Learning (MARL) for Pareto-Optimal and
Egalitarian Policy Synthesis in Mixed-Motive Environments*, matching the
architecture, milestones and pilot protocol documented in the accompanying
**Interim Progress Report**.

## What this codebase contains

| Component | File | Report section |
| --- | --- | --- |
| `MixedMotiveResourceEnv` — N-agent Dec-POMDP with heterogeneous hotspot arrivals, congestion-attracted shared demand, 3 reward regimes (`asymmetric_hotspot`, `public_good_dilemma`, `mixed_zero_negative`), 5 actions incl. Cooperate-Assist (τ = 0.35) | `environments/mixed_motive_env.py` | §3, Fig. 4 |
| Fairness engine — translation-safe Gini, Jain's index, Rawlsian maximin, reward variance, CVR (signed-safe, zero-dispersion guarded) | `src/fairness_metrics.py` | §3.1 |
| Vectorized decentralized actors (`BatchedAgentMLP`), centralized critics, dual critic, monotonic QMIX mixer | `src/networks.py` | §4, Fig. 5 |
| `IndependentPPOAgent` (IPPO), `MAPPOAgent` (utilitarian), `QMIXAgent`, `FairMAPPOAgent` (Lagrangian constrained MAPPO) | `algorithms/` | §5 |
| CMDP machinery — trajectory fairness monitor (dense running-inequality cost), dual centralized critics V_social / V_cost, per-agent Lagrangian weighting via analytic ∂G/∂R_i, projected dual ascent on λ (signed, margin-aware, deployment-pooled) | `algorithms/fair_mappo.py` | §4 |
| Episode collection, batching, GAE, trainer, evaluation protocol | `src/rollout.py`, `src/trainer.py`, `src/evaluation.py` | §5-6 |
| Verification suite — metrics, env shapes/actions, seed reproducibility, 4-algorithm training smoke + Gini-gradient finite-difference checks | `tests/` | §5.1 |

## Installation

```bash
pip install -r requirements.txt   # torch (CPU is enough), numpy, matplotlib, pytest
pytest tests/ -q                  # 38 tests, ~5 s on CPU
```

## Reproducing the studies

```bash
python3 scripts/run_pilot.py        # single-seed pilot (seed=42, 260 episodes, 25 eval, eps=0.12)
python3 scripts/run_benchmark.py    # 5-seed benchmark with 95% CIs (Sec. 7.1 milestone 1)
python3 scripts/run_pareto.py       # epsilon sweep {0.05,...,0.30} -> Pareto frontier (milestone 2)
python3 scripts/run_ablations.py    # fixed-lambda / dual-lr / Jain / equal-weight / N in {3,4,6,8} (milestone 3)
bash scripts/run_all.sh             # everything in sequence
```

Every script accepts `--quick` for a reduced-episode first pass. Results
(JSON + CSV + figures) are written under `results/{pilot,benchmark,pareto,ablations}/`.

## Pilot result (seed 42, 260 episodes, 25 greedy eval episodes, ε = 0.12)

| Algorithm | Social Welfare | Gini | Jain | Min Reward | CVR (ε=0.12) | Assist Rate | Agent Returns [A0..A3] |
| --- | --- | --- | --- | --- | --- | --- | --- |
| IPPO (Baseline) | 124.99 | 0.207 | 0.857 | 12.04 | 80.0% | 0.000 | [13.9, 36.5, 41.7, 32.9] |
| MAPPO (Utilitarian) | 268.60 | 0.117 | 0.949 | 41.63 | 52.0% | 0.168 | [81.9, 75.0, 70.1, 41.6] |
| QMIX (Value Decomp.) | 233.94 | 0.156 | 0.923 | 34.37 | 100.0% | 0.200 | [76.1, 72.3, 34.4, 51.2] |
| **Fair-MAPPO (Lagrangian)** | **286.83** | **0.053** | **0.989** | **59.74** | **0.0%** | 0.081 | [78.0, 77.2, 71.9, 59.7] |

Empirical findings replicated from the interim report:

1. **Utilitarian inequality confirmed** — unconstrained baselines breach the
   fairness threshold (CVR 52-100%) and leave the hotspot agent depressed
   (min return 12-42 vs 60-78 for peripherals). IPPO never assists (rate
   exactly 0.000): Cooperate-Assist costs the acting agent and only benefits
   peers, so a purely self-interested gradient abandons it.
2. **Lagrangian response** — Fair-MAPPO's multiplier λ ascends from 0 as the
   deployed (greedy) policy violates the constraint, doubles the worst-off
   agent's return (12.0 → 59.7), drives CVR to 0%, and *increases* total
   welfare (286.8 vs 233.9-268.6): cooperation prevents the overflow-cascade
   externality, so fairness and efficiency are complementary here.
3. **Convergence stability** — λ rises in discrete steps (0 → 0.837) and the
   evaluation CVR falls to 0% once the constraint binds (see
   `results/pilot/training_curves.png`).

## Design notes (differences from the interim report's sketch)

- The report's SUMO/TraCI reference repository was audited but not used as a
  dependency (as stated in §1.2 of the report); the lightweight
  `MixedMotiveResourceEnv` replaces it.
- Assist semantics: Cooperate-Assist transfers τ = 0.35 × the most-burdened
  peer's backlog (capped at 2.0 units) — strong exactly when someone is
  buried, which makes the fairness mechanism discoverable.
- The dual ascent is *signed* (λ decays when the constraint holds with slack)
  and judges the deployed greedy policy with a deployment margin
  (ε_target = 0.85 ε); without this, λ never fired because the stochastic
  sampling policy satisfied the constraint while the greedy policy violated it.
- EXPLOIT dumps ε·served backlog onto a random peer and charges the victim
  immediate congestion damage — creating the mixed-motive temptation without
  a "designated victim" that the scale-free Gini constraint could game.
- Exact decimals differ from the report's pilot table (fresh implementation,
  different RNG stream); the qualitative pattern and magnitudes match.

## Repository layout

```
Constrained_MARL_Fairness_Optimization_Final/
├── environments/mixed_motive_env.py    # Dec-POMDP simulation
├── src/                                # fairness metrics, networks, rollout, trainer, evaluation
├── algorithms/                         # IPPO, MAPPO, QMIX, Fair-MAPPO (+ registry)
├── tests/                              # pytest verification suite (§5.1)
├── scripts/                            # pilot / benchmark / pareto / ablations runners
└── results/                            # generated JSON, CSV and figure artifacts
```

## References

1. Zimmer et al. (2021). *Learning Fair Policies in Decentralized Cooperative MARL.* ICML.
2. Tessler et al. (2019). *Reward Constrained Policy Optimization.* ICLR.
3. Yu et al. (2022). *The Surprising Effectiveness of PPO in Cooperative Multi-Agent Games.* NeurIPS.
4. Rashid et al. (2018). *QMIX: Monotonic Value Function Factorisation.* ICML.
5. Alai & Abidi (2025). *TraffIQ: Intelligent Traffic Signal Control Using DRL* (reference repository).
