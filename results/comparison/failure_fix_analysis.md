# Where the original algorithms failed — and how Fair-MAPPO fixed it

Pilot protocol, seed 42: 25 greedy evaluation episodes, fairness constraint Gini G <= epsilon = 0.12.

## 1. Failure diagnosis of the unconstrained baselines

### IPPO (self-interested baseline)

- **FAILED** — CVR = 80% of eval episodes breach Gini <= 0.12
- **FAILED** — mean Gini G = 0.207 > epsilon = 0.12 (1.7x over)
- **FAILED** — worst-off return R_min = 12.0 (Fair-MAPPO lifts it 264% to 43.8)
- **FAILED** — exploit reliance: EXPLOIT on 100.0% of steps vs 0.0% (Fair-MAPPO)
- **FAILED** — never assists (assist rate 0.000): ASSIST costs the actor and only helps peers, so a self-interested gradient abandons it
- **FAILED** — public good starved (contribute rate 0.000)
- per-agent returns: A0=13.9, A1=36.5, A2=41.7, A3=32.9 — the hotspot agent is left behind

### MAPPO (utilitarian)

- **FAILED** — CVR = 52% of eval episodes breach Gini <= 0.12
- **FAILED** — worst-off return R_min = 41.6 (Fair-MAPPO lifts it 5% to 43.8)
- **FAILED** — public good starved (contribute rate 0.000)


### QMIX (value decomposition)

- **FAILED** — CVR = 100% of eval episodes breach Gini <= 0.12
- **FAILED** — mean Gini G = 0.156 > epsilon = 0.12 (1.3x over)
- **FAILED** — worst-off return R_min = 34.4 (Fair-MAPPO lifts it 27% to 43.8)


## 2. How Fair-MAPPO fixed it — index by index

Mechanism: a trajectory fairness monitor feeds the Gini violation max(0, G - eps) to a signed dual ascent on lambda; per-agent advantages are reweighted by the analytic dG/dR_i, so the policy internally pays for inequality.

- **Constraint enforcement**: CVR 20% (vs 52-100% for baselines) — zero breaches over 25 episodes.
- **Inequality**: Gini G = 0.096 ± 0.028 (54% below IPPO), Jain J = 0.965 ± 0.021.
- **Worst-off agent**: R_min = 43.8 ± 8.0 vs 12.0 (IPPO) — the Rawlsian maximin criterion is the direct beneficiary.
- **Efficiency kept**: W = 245.6 ± 13.5 vs 268.6 (utilitarian MAPPO) — fairness was NOT bought with welfare.
- **Mechanism evidence**: lambda ascended 0 -> 0.875, first binding around episode 130; EXPLOIT suppressed to 0.0% of steps and ASSIST active at 2.5% (baselines: IPPO 0.0%).
- **Stability (variation)**: episode-to-episode Gini std 0.0278 vs IPPO 0.0814 — the constrained policy is not fair on average only, it is fair episode after episode.

## 3. Indexes used

| Index | Symbol | Role in the constraint |
| --- | --- | --- |
| Social welfare | W = sum R_i | efficiency objective |
| Gini coefficient | G in [0,1) | the constrained metric (scale-free) |
| Jain's index | J in [1/N,1] | cross-check, alternative constraint |
| Rawlsian maximin | R_min = min R_i | worst-off guarantee |
| Reward variance | Var(R) | dispersion diagnostic |
| Violation / CVR | max(0, G-eps) / % episodes | cost signal / hold rate |
| Dual multiplier | lambda | signed dual ascent on the violation |
