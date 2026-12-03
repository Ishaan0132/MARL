"""Ablations & scalability study (report Section 7.1, milestone 3).

Ablations (seed 42, default env unless stated):
  unconstrained_lambda0   Fair-MAPPO with lambda fixed at 0 (constraint off)
  fixed_lambda_0.5/2.0    Fair-MAPPO with a constant Lagrange multiplier
  dual_lr_0.1/0.3         dual-ascent learning-rate sensitivity (default 0.5)
  jain_constraint         Fairness Constraint Critic on Jain's index (J >= 0.95)
  equal_weighting         unweighted CMDP penalty (no Gini-gradient weights)
Scalability: team sizes N in {3, 4, 6, 8} for MAPPO vs Fair-MAPPO.

Usage:  python scripts/run_ablations.py [--quick]
"""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.utils import save_json
from scripts.run_pareto import train_eval
from scripts.run_pilot import EPSILON, SEED

ABLATION_EPS = 0.95   # Jain's index constraint J(R) >= 0.95


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()

    out: dict[str, dict] = {}

    # ---- multiplier ablations (Fair-MAPPO, N=4, gini) -------------------
    for label, kwargs in [
        ("unconstrained_lambda0", dict(lambda_mode="fixed", fixed_lambda=0.0)),
        ("fixed_lambda_0.5", dict(lambda_mode="fixed", fixed_lambda=0.5)),
        ("fixed_lambda_2.0", dict(lambda_mode="fixed", fixed_lambda=2.0)),
        ("dual_lr_0.1", dict(lambda_lr=0.1)),
        ("dual_lr_0.3", dict(lambda_lr=0.3)),
        ("equal_weighting", dict(weighting="equal")),
        ("jain_constraint", dict(metric="jain", epsilon=ABLATION_EPS)),
    ]:
        print(f">>> ablation {label} ...", flush=True)
        eps = kwargs.pop("epsilon", EPSILON)   # jain_constraint overrides EPSILON
        out[label] = train_eval("fair_mappo", eps, quick=args.quick, **kwargs)
        ev = out[label]
        print(f"    SW={ev['social_welfare']:.1f} G={ev['gini']:.3f} "
              f"J={ev['jain']:.3f} min={ev['min_reward']:.1f} "
              f"lam_end={(ev['lambda_trace'][-1] if ev['lambda_trace'] else 0):.2f}",
              flush=True)

    # ---- scalability: team size N for MAPPO vs Fair-MAPPO ----------------
    for n in [3, 4, 6, 8]:
        for name in ["mappo", "fair_mappo"]:
            label = f"team_n{n}_{name}"
            print(f">>> {label} ...", flush=True)
            out[label] = train_eval(name, EPSILON, n_agents=n, quick=args.quick)
            ev = out[label]
            print(f"    SW={ev['social_welfare']:.1f} G={ev['gini']:.3f} "
                  f"CVR={ev['cvr']:.2f}", flush=True)

    out["_meta"] = {"seed": SEED, "epsilon": EPSILON, "jain_epsilon": ABLATION_EPS}
    proj = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    save_json(out, os.path.join(proj, "results", "ablations", "ablations.json"))
    print(f"\nsaved results to results/ablations/ablations.json")


if __name__ == "__main__":
    main()
