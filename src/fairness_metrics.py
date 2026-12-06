"""Fairness metrics engine for the Constrained MARL project.

Implements the mathematical formulation of Section 3.1 of the interim report
for an episode return vector R = (R_1, ..., R_N):

    W_social(R) = sum_i R_i
    R_min(R)    = min_i R_i
    G(R)        = sum_{i,j} |R~_i - R~_j| / (2 * N * sum_i R~_i)
    J(R)        = (sum_i R~_i)^2 / (N * sum_i R~_i^2)

where R~_i = R_i - min_k R_k whenever min_k R_k < 0 (translation-safe shift)
and R~_i = R_i otherwise.  Zero-dispersion guard: G = 0 and J = 1 whenever all
returns are equal (including the all-zero shifted case, which would otherwise
divide by zero).

All computations are *signed-safe*: episode returns may be negative (e.g. the
``mixed_zero_negative`` reward regime) without producing NaNs or negative
Gini values.
"""

from __future__ import annotations

from typing import Dict, Iterable, Sequence

import numpy as np


def _as_array(returns: Sequence[float] | np.ndarray) -> np.ndarray:
    r = np.asarray(returns, dtype=np.float64)
    if r.ndim != 1 or r.size == 0:
        raise ValueError(f"expected a non-empty 1-D return vector, got shape {r.shape}")
    if not np.all(np.isfinite(r)):
        raise ValueError("returns contain non-finite values")
    return r


def _shifted(returns: np.ndarray) -> np.ndarray:
    """Translation-safe shift: subtract min when it is negative."""
    mn = float(returns.min())
    if mn < 0.0:
        return returns - mn
    return returns


def social_welfare(returns: Sequence[float] | np.ndarray) -> float:
    """W_social(R) = sum_i R_i (global system efficiency)."""
    return float(np.sum(_as_array(returns)))


def rawlsian_maximin(returns: Sequence[float] | np.ndarray) -> float:
    """R_min(R) = min_i R_i (worst-off agent; Rawlsian maximin criterion)."""
    return float(np.min(_as_array(returns)))


def gini_coefficient(returns: Sequence[float] | np.ndarray) -> float:
    """Translation-safe Gini coefficient G(R) in [0, 1); 0 for equal returns.

    G(R) = sum_{i,j} |R~_i - R~_j| / (2 * N * sum_i R~_i)  with the
    zero-dispersion guard G = 0 when sum_i R~_i == 0.
    """
    r = _as_array(returns)
    r = _shifted(r)
    total = float(r.sum())
    if total <= 0.0:  # all-equal (or degenerate) returns -> zero dispersion
        return 0.0
    abs_diff_sum = float(np.abs(r[:, None] - r[None, :]).sum())
    return abs_diff_sum / (2.0 * r.size * total)


def jains_index(returns: Sequence[float] | np.ndarray) -> float:
    """Jain's Fairness Index J(R) in [1/N, 1]; 1 for equal returns.

    J(R) = (sum_i R~_i)^2 / (N * sum_i R~_i^2)  with the guard J = 1 when all
    returns are equal (covers the all-zero shifted case).
    """
    r = _as_array(returns)
    r = _shifted(r)
    if bool(np.all(r == r[0])):  # zero-dispersion guard (incl. all-zero shift)
        return 1.0
    denom = r.size * float(np.square(r).sum())
    if denom <= 0.0:
        return 1.0
    return float(r.sum()) ** 2 / denom


def reward_variance(returns: Sequence[float] | np.ndarray) -> float:
    """Population variance of the (unshifted) episode returns."""
    r = _as_array(returns)
    return float(np.var(r))


def constraint_violation(returns: Sequence[float] | np.ndarray,
                         epsilon: float,
                         metric: str = "gini") -> float:
    """Positive scalar violation of the fairness constraint for one episode.

    metric == "gini":  max(0, G(R) - epsilon)   (G must stay <= epsilon)
    metric == "jain":  max(0, epsilon - J(R))   (J must stay >= epsilon)
    """
    r = _as_array(returns)
    if metric == "gini":
        return max(0.0, gini_coefficient(r) - float(epsilon))
    if metric == "jain":
        return max(0.0, float(epsilon) - jains_index(r))
    raise ValueError(f"unknown fairness metric {metric!r}")


def constraint_violation_rate(episode_returns: Iterable[Sequence[float]],
                              epsilon: float,
                              metric: str = "gini") -> float:
    """CVR: fraction of evaluation episodes whose fairness threshold was breached."""
    eps = list(episode_returns)
    if not eps:
        raise ValueError("constraint_violation_rate requires at least one episode")
    violations = [constraint_violation(r, epsilon, metric) > 0.0 for r in eps]
    return float(np.mean(violations))


def fairness_snapshot(returns: Sequence[float] | np.ndarray,
                      epsilon: float | None = None,
                      metric: str = "gini") -> Dict[str, float]:
    """All fairness statistics for a single return vector, as a dict."""
    r = _as_array(returns)
    snap = {
        "social_welfare": social_welfare(r),
        "min_reward": rawlsian_maximin(r),
        "gini": gini_coefficient(r),
        "jain": jains_index(r),
        "variance": reward_variance(r),
    }
    if epsilon is not None:
        snap["violation"] = constraint_violation(r, epsilon, metric)
        snap["violated"] = float(snap["violation"] > 0.0)
    return snap


def aggregate_episode_metrics(episode_returns: Iterable[Sequence[float]],
                              epsilon: float | None = None,
                              metric: str = "gini") -> Dict[str, float]:
    """Aggregate per-episode return vectors into the report-table statistics.

    Every statistic is averaged over episodes except the constraint violation
    rate, which is the fraction of episodes breaching the threshold.

    Variation is reported alongside each mean: ``<key>_std`` (population std
    across episodes), ``<key>_min``, ``<key>_max`` and ``<key>_cv`` (std
    divided by |mean|, 0 when the mean is 0) for the five return-vector
    statistics.
    """
    eps = [_as_array(r) for r in episode_returns]
    if not eps:
        raise ValueError("aggregate_episode_metrics requires at least one episode")
    snaps = [fairness_snapshot(r, epsilon, metric) for r in eps]
    keys = ["social_welfare", "min_reward", "gini", "jain", "variance"]
    agg: Dict[str, float] = {}
    for k in keys:
        vals = np.array([s[k] for s in snaps], dtype=np.float64)
        agg[k] = float(vals.mean())
        std = float(vals.std())
        agg[k + "_std"] = std
        agg[k + "_min"] = float(vals.min())
        agg[k + "_max"] = float(vals.max())
        agg[k + "_cv"] = std / abs(agg[k]) if abs(agg[k]) > 1e-12 else 0.0
    if epsilon is not None:
        agg["cvr"] = float(np.mean([s["violated"] for s in snaps]))
    return agg
