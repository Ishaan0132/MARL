# 4-Algorithm comparison with per-episode variation

Pilot protocol: seed 42, 260 training episodes, **25 greedy evaluation episodes**, epsilon = 0.12. Values are mean ± std across the 25 evaluation episodes (variation of each index under the deployed greedy policy).

| Algorithm | social_welfare (W) | gini (G) | jain (J) | min_reward (min) | variance (Var) | CVR | exploit | assist | contribute | idle | λ final |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| IPPO (self-interested baseline) | 124.99 ± 19.61 | 0.2071 ± 0.0814 | 0.8566 ± 0.0882 | 12.04 ± 11.17 | 168.37 ± 110.45 | 80% | 100.0% | 0.0% | 0.0% | 0.0% | 0.000 |
| MAPPO (utilitarian) | 268.60 ± 4.27 | 0.1173 ± 0.0155 | 0.9494 ± 0.0132 | 41.63 ± 4.44 | 239.62 ± 59.15 | 52% | 2.0% | 16.8% | 0.0% | 0.0% | 0.000 |
| QMIX (value decomposition) | 233.94 ± 1.27 | 0.1563 ± 0.0028 | 0.9232 ± 0.0022 | 34.37 ± 0.18 | 284.51 ± 10.25 | 100% | 0.0% | 20.0% | 25.0% | 0.0% | 0.000 |
| Fair-MAPPO (Lagrangian constrained) | 245.61 ± 13.48 | 0.0958 ± 0.0278 | 0.9650 ± 0.0207 | 43.81 ± 8.04 | 132.46 ± 71.69 | 20% | 0.0% | 2.5% | 0.0% | 0.0% | 0.875 |

## Per-agent returns (mean ± std over eval episodes)

| Algorithm | Agent 0 (hotspot) | Agent 1 | Agent 2 | Agent 3 | worst-off std |
| --- | --- | --- | --- | --- | --- |
| IPPO (self-interested baseline) | 13.87 ± 13.55 | 36.51 ± 11.32 | 41.74 ± 3.48 | 32.87 ± 1.86 | 0 (std 13.55) |
| MAPPO (utilitarian) | 81.89 ± 1.14 | 75.03 ± 0.93 | 70.06 ± 1.38 | 41.63 ± 4.44 | 3 (std 4.44) |
| QMIX (value decomposition) | 76.08 ± 0.82 | 72.33 ± 0.82 | 34.37 ± 0.18 | 51.16 ± 0.85 | 2 (std 0.18) |
| Fair-MAPPO (Lagrangian constrained) | 43.81 ± 8.04 | 67.41 ± 7.78 | 71.43 ± 1.05 | 62.96 ± 0.64 | 0 (std 8.04) |

## Variation difference (spread of each index across episodes)

Coefficient of variation CV = std/|mean|: how unstable each policy's fairness profile is from episode to episode.

| Algorithm | social_welfare CV | gini CV | jain CV | min_reward CV | variance CV |
| --- | --- | --- | --- | --- | --- | --- |
| IPPO (self-interested baseline) | 0.157 | 0.393 | 0.103 | 0.928 | 0.656 |
| MAPPO (utilitarian) | 0.016 | 0.133 | 0.014 | 0.107 | 0.247 |
| QMIX (value decomposition) | 0.005 | 0.018 | 0.002 | 0.005 | 0.036 |
| Fair-MAPPO (Lagrangian constrained) | 0.055 | 0.290 | 0.021 | 0.183 | 0.541 |
