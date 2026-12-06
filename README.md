# Fairness-Constrained MARL for Mixed-Motive Resource Allocation

Implementation and reproducibility package for **Project Synopsis 2 - Constrained
Multi-Agent Systems**: constrained multi-agent reinforcement learning for
Pareto-optimal and egalitarian policy synthesis in mixed-motive environments.

The project introduces `MixedMotiveResourceEnv`, a four-agent queueing game with
asymmetric demand, a shared public good, and actions that can help or exploit
peers, and **Fair-MAPPO**, a constrained MARL method that augments MAPPO with a
dual cost critic, analytic Gini-gradient weights, and projected dual ascent.

## Status

- Single-seed pilot, five-seed benchmark, and epsilon sweep are complete.
- All figures are generated from the checked-in JSON/CSV artifacts, and the
  report tables reproduce those artifacts.
- `pytest tests/ -q` currently passes **35 tests in under 10 seconds** on CPU.
- Ablation and scalability runs are implemented in `scripts/run_ablations.py` but
  have **not** been completed, so `results/ablations/` does not exist.

## Final report

| Artifact | Path |
| --- | --- |
| Springer-format report (12 pages) | `report/IshaanShaikh_ConstrainedMARL.docx` |
| PDF preview | `report/IshaanShaikh_ConstrainedMARL.pdf` |
| Project presentation (17 slides) | `report/IshaanShaikh_FairMAPPO.pptx` |
| Report document builder | `report/build_report.py` |
| Figure generator | `report/make_figures.py` |
| Presentation builder | `report/build_deck.py` |
| Presentation figure generator | `report/make_deck_figures.py` |
| Patched, macro-free template | `report/_template.docx` |

The report uses the Springer proceedings template in `report/` and describes the
current checked-in results. The affiliation line in the report is a placeholder
that must be edited before submission.

## What this codebase contains

| Component | File | Report section |
| --- | --- | --- |
| `MixedMotiveResourceEnv` - four-agent Dec-POMDP with hotspot arrivals, congestion-attracted shared demand, three reward regimes, and five actions | `environments/mixed_motive_env.py` | Section 3.1, Fig. 1 |
| Fairness engine - translation-safe Gini, Jain's index, Rawlsian maximin, reward variance, and CVR | `src/fairness_metrics.py` | Section 3.2, Eq. 1-2 |
| Vectorized decentralized actors, centralized critics, dual critics, and a monotonic QMIX mixer | `src/networks.py` | Section 4, Fig. 2 |
| IPPO, MAPPO, QMIX, and Fair-MAPPO implementations | `algorithms/` | Sections 4-5 |
| CMDP machinery - dense running-Gini cost, dual critics, analytic Gini-gradient weights, and projected dual ascent on lambda | `algorithms/fair_mappo.py` | Sections 3.3 and 4, Eq. 3-6 |
| Rollout collection, batching, GAE, training loop, and evaluation protocol | `src/rollout.py`, `src/trainer.py`, `src/evaluation.py` | Section 5 |
| Verification suite - metrics, environment shapes, seed reproducibility, training smoke tests, and Gini-gradient finite-difference checks | `tests/` | - |
| Optional SUMO/TraCI visualization | `scripts/visualize_sumo.py`, `visualization/` | - |

## Installation

Python 3.10+ and a CPU are sufficient for the experiments.

```bash
python -m venv venv
# Windows
venv\Scripts\activate
# macOS/Linux
# source venv/bin/activate

pip install -r requirements.txt
pytest tests/ -q
```

Expected test result:

```text
35 passed in under 10s
```

The earlier README claimed 38 tests; the current suite has 35.

## Reproducing the studies

```bash
python scripts/run_pilot.py       # seed 42, 260 episodes, 25 greedy eval episodes, eps=0.12
python scripts/run_benchmark.py   # seeds 42-46, mean +/- 95% CI
python scripts/run_pareto.py      # eps in {0.05, 0.08, 0.12, 0.16, 0.22, 0.30}
```

Each of these study scripts accepts `--quick` for a reduced-episode first pass.
Results are written under `results/{pilot,benchmark,pareto}/` as JSON, CSV, and
PNG artifacts. `bash scripts/run_all.sh` runs all four studies, including the
ablation runner.

On CPU, a 260-episode run takes roughly 1-2 minutes. The full five-seed benchmark
(four algorithms, five seeds) took about 37 minutes.

To rebuild the report after changing the results:

```bash
python report/make_figures.py
python report/build_report.py
```

`build_report.py` reads `report/_template.docx` and writes
`report/IshaanShaikh_ConstrainedMARL.docx`.

The presentation uses a separate, deck-native figure set in the same cream and
brown palette:

```bash
python report/make_deck_figures.py
python report/build_deck.py
```

`build_deck.py` writes `report/IshaanShaikh_FairMAPPO.pptx` and reads the six
PNG assets in `report/deck_assets/`.

## Experimental protocol

- Four agents, 200-step episodes, 260 training episodes, one PPO update every
  10 episodes.
- Final evaluation uses 25 fresh episodes with greedy actions; training-time
  evaluation uses 5 episodes every 20 episodes.
- The training environment is seeded with `s`, the evaluation environment with
  `s + 555`.
- The fairness threshold is `eps = 0.12` unless stated otherwise.
- The benchmark reports the mean and a normal-approximation 95% confidence
  interval, `1.96 * s / sqrt(n)`, over five seeds.

## Pilot results (seed 42, 260 episodes, 25 greedy evaluation episodes, eps = 0.12)

| Algorithm | Social welfare | Gini | Jain | Min return | CVR | Assist rate | Returns [A0..A3] |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| IPPO | 124.99 | 0.207 | 0.857 | 12.04 | 80.0% | 0.000 | [13.9, 36.5, 41.7, 32.9] |
| MAPPO | 268.60 | 0.117 | 0.949 | 41.63 | 52.0% | 0.168 | [81.9, 75.0, 70.1, 41.6] |
| QMIX | 233.94 | 0.156 | 0.923 | 34.37 | 100.0% | 0.200 | [76.1, 72.3, 34.4, 51.2] |
| **Fair-MAPPO** | **245.61** | **0.096** | **0.965** | **43.81** | **20.0%** | **0.025** | **[43.8, 67.4, 71.4, 63.0]** |

Findings:

1. **Unconstrained methods are unequal.** MAPPO obtains the highest pilot social
   welfare but has Gini 0.117 and CVR 52%. QMIX has CVR 100%, and IPPO is the
   least efficient and most unequal baseline (Gini 0.207, CVR 80%). IPPO never
   uses ASSIST.
2. **Fair-MAPPO is fairest in the pilot.** It reaches the lowest Gini (0.096),
   the highest Jain index (0.965), and the highest worst-off return (43.81),
   while retaining 245.61 social welfare (91.4% of MAPPO).
3. **The fairness cost is real.** Fair-MAPPO gives up 23.0 social welfare
   relative to MAPPO to reduce Gini from 0.117 to 0.096.
4. **The pilot is not a guarantee.** Fair-MAPPO still violates `eps = 0.12` in
   20% of evaluation episodes, and the pilot is a favourable seed. The five-seed
   benchmark below is the stronger evidence.

## Five-seed benchmark (seeds 42-46, mean +/- 95% CI)

| Algorithm | Social welfare | Gini | Jain | Min return | CVR | Assist rate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| IPPO | 123.60 +/- 2.27 | 0.198 +/- 0.010 | 0.864 +/- 0.010 | 13.21 +/- 1.16 | 0.760 +/- 0.025 | 0.000 +/- 0.000 |
| MAPPO | 200.49 +/- 43.83 | 0.225 +/- 0.065 | 0.812 +/- 0.083 | -13.88 +/- 37.34 | 0.904 +/- 0.188 | 0.243 +/- 0.040 |
| QMIX | 208.85 +/- 21.28 | 0.223 +/- 0.078 | 0.837 +/- 0.091 | 12.66 +/- 23.49 | 0.976 +/- 0.047 | 0.162 +/- 0.113 |
| Fair-MAPPO | 212.21 +/- 43.57 | **0.183 +/- 0.072** | **0.866 +/- 0.096** | 4.10 +/- 46.14 | **0.752 +/- 0.318** | 0.273 +/- 0.151 |

Fair-MAPPO has the lowest mean Gini and CVR, but the confidence intervals overlap
those of IPPO and MAPPO and its seed variance is much larger. Per-seed Gini:

| Algorithm | Seed 42 | Seed 43 | Seed 44 | Seed 45 | Seed 46 |
| --- | ---: | ---: | ---: | ---: | ---: |
| IPPO | 0.207 | 0.205 | 0.206 | 0.189 | 0.183 |
| MAPPO | 0.117 | 0.271 | 0.181 | 0.268 | 0.290 |
| QMIX | 0.156 | 0.345 | 0.288 | 0.177 | 0.148 |
| Fair-MAPPO | 0.096 | 0.267 | 0.271 | 0.158 | 0.121 |

Only seed 42 satisfies `eps = 0.12`. Seeds 43 and 44 collapse to Gini near 0.27
and welfare 153-163. A post-hoc paired comparison of Fair-MAPPO against IPPO
gives a mean Gini difference of -0.015 with 95% CI [-0.112, 0.081], and a CVR
difference of -0.008 with 95% CI [-0.486, 0.470]. Neither difference is
statistically distinguishable from zero.

## Epsilon sweep (seed 42, 25 evaluation episodes)

| eps | Social welfare | Gini | CVR | Assist rate |
| ---: | ---: | ---: | ---: | ---: |
| 0.05 | 209.91 | 0.196 | 1.00 | 0.000 |
| 0.08 | 210.68 | 0.199 | 1.00 | 0.000 |
| **0.12** | **245.61** | **0.096** | **0.20** | **0.025** |
| 0.16 | 210.83 | 0.200 | 0.80 | 0.000 |
| 0.22 | 210.68 | 0.199 | 0.24 | 0.000 |
| 0.30 | 210.68 | 0.199 | 0.04 | 0.000 |

The sweep is non-monotone. Only `eps = 0.12` lands in the fair, high-welfare
region; the other settings collapse near Gini 0.20. The high CVR at `eps = 0.12`
shows that even the selected point is not a certification. The sweep is best
treated as evidence of sensitivity, not as a measured Pareto frontier.

## Result provenance

The checked-in JSON/CSV files are the source of truth. The values in this README
supersede older interim-report numbers. In particular, the current Fair-MAPPO
pilot row is **245.61 social welfare / 0.096 Gini / 20% CVR**, not the earlier
286.83 / 0.053 / 0% claim.

## Design notes

- The core experiments use the lightweight `MixedMotiveResourceEnv`; the
  SUMO/TraCI visualization is optional and not required to reproduce any result.
- Environment: four agents, 200 steps, queue capacity 8, five actions (`IDLE`,
  `SERVE`, `EXPLOIT`, `CONTRIBUTE`, `ASSIST`), local Poisson arrivals plus shared
  demand routed 60% by hotspot profile and 40% by current congestion.
- ASSIST transfers 35% of the most-burdened peer's backlog, capped at 2.0 units,
  at a cost of 0.05. EXPLOIT serves up to two units but dumps 60% of the served
  amount onto a peer. Overflow spills half of the excess onto the most-loaded
  peer.
- Fair-MAPPO uses a dense running-Gini cost, separate social and cost critics,
  analytic Gini-gradient weights clipped to [-3, 3] (positive part only), and a
  signed projected dual ascent. The multiplier warm-up is eight updates (80
  episodes), with `eta_lambda = 0.5`, `lambda_max = 4`, and dual target
  `0.85 * eps`. The update averages the three most recent greedy evaluation
  violations.
- The Gini coefficient is translation-safe: returns are shifted when the minimum
  is negative, and the degenerate all-zero case is defined as Gini 0, Jain 1.

## Repository layout

```text
MARL/
|-- algorithms/          # IPPO, MAPPO, QMIX, Fair-MAPPO
|-- environments/        # MixedMotiveResourceEnv and regime presets
|-- src/                 # metrics, networks, rollout, trainer, evaluation
|-- scripts/             # pilot, benchmark, pareto, ablation, visualization
|-- tests/               # 35 pytest checks
|-- results/             # checked-in JSON, CSV, and figure artifacts
|-- report/              # Springer report, figures, and builders
|-- visualization/       # optional SUMO/TraCI rendering
|-- requirements.txt
`-- README.md
```

## Known limitations

- Ablations and scalability runs are implemented but not included in the
  current report; there is no `results/ablations/` directory.
- Only the `asymmetric_hotspot` regime is benchmarked. The other two regimes are
  implemented but not evaluated.
- Five seeds are enough to expose seed sensitivity but not enough for tight
  confidence intervals.
- The report uses a placeholder affiliation; update it before submission.

## Key references

1. Siddique, U., Weng, P., Zimmer, M. (2020). *Learning Fair Policies in
   Decentralized Cooperative Multi-Agent Reinforcement Learning.* ICML.
2. Tessler, C., Mankowitz, D. J., Mannor, S. (2019). *Reward Constrained Policy
   Optimization.* ICLR.
3. Yu, C., et al. (2022). *The Surprising Effectiveness of PPO in Cooperative
   Multi-Agent Games.* NeurIPS Datasets and Benchmarks.
4. Rashid, T., et al. (2018). *QMIX: Monotonic Value Function Factorisation for
   Deep Multi-Agent Reinforcement Learning.* ICML.
5. Schulman, J., et al. (2017). *Proximal Policy Optimization Algorithms.*
   arXiv:1707.06347.
