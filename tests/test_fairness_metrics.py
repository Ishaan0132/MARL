"""Unit tests for the fairness metrics engine (report Section 5.1, row 1).

Covers: equal returns, all-zero returns, extreme unequal [0,0,0,100],
negative [-5,5], the mixed signed vector, CVR arithmetic, monotonicity and
aggregation behaviour.
"""

import numpy as np
import pytest

from src.fairness_metrics import (aggregate_episode_metrics, constraint_violation,
                                  constraint_violation_rate, fairness_snapshot,
                                  gini_coefficient, jains_index, rawlsian_maximin,
                                  reward_variance, social_welfare)


class TestKnownExamples:
    def test_equal_returns(self):
        r = [10.0, 10.0, 10.0, 10.0]
        assert gini_coefficient(r) == pytest.approx(0.0)
        assert jains_index(r) == pytest.approx(1.0)
        assert reward_variance(r) == pytest.approx(0.0)
        assert rawlsian_maximin(r) == pytest.approx(10.0)
        assert social_welfare(r) == pytest.approx(40.0)

    def test_all_zero_returns(self):
        r = [0.0, 0.0, 0.0, 0.0]
        # zero-dispersion guard: no NaN, G = 0 and J = 1
        assert gini_coefficient(r) == pytest.approx(0.0)
        assert jains_index(r) == pytest.approx(1.0)

    def test_extreme_unequal(self):
        r = [0.0, 0.0, 0.0, 100.0]
        assert gini_coefficient(r) == pytest.approx(0.75)
        assert jains_index(r) == pytest.approx(0.25)
        assert rawlsian_maximin(r) == pytest.approx(0.0)

    def test_negative_returns_shifted(self):
        r = [-5.0, 5.0]
        # translation-safe shift R~ = [0, 10] -> G = 0.5, J = 0.5
        assert gini_coefficient(r) == pytest.approx(0.5)
        assert jains_index(r) == pytest.approx(0.5)
        assert rawlsian_maximin(r) == pytest.approx(-5.0)

    def test_mixed_signed_vector(self):
        r = [-5.0, 5.0, 0.0, 100.0]
        # shifted R~ = [0, 10, 5, 105]: G = 640/960, J = 14400/44600
        assert gini_coefficient(r) == pytest.approx(640.0 / 960.0)
        assert jains_index(r) == pytest.approx(14400.0 / 44600.0)
        assert rawlsian_maximin(r) == pytest.approx(-5.0)
        assert social_welfare(r) == pytest.approx(100.0)

    def test_uniform_gradient_vector(self):
        r = [1.0, 2.0, 3.0, 4.0]
        assert gini_coefficient(r) == pytest.approx(0.25)
        assert jains_index(r) == pytest.approx(100.0 / 120.0)  # (sum)^2/(N*sumsq)


class TestCvrMath:
    def test_cvr_counts_breached_episodes(self):
        episodes = [[1.0, 1.0, 1.0, 1.0],       # G = 0 -> no violation
                    [0.0, 0.0, 0.0, 100.0],     # G = 0.75 -> violation at eps=0.12
                    [1.0, 2.0, 3.0, 4.0]]       # G = 0.25 -> violation
        assert constraint_violation_rate(episodes, epsilon=0.12) == pytest.approx(2.0 / 3.0)
        assert constraint_violation_rate(episodes, epsilon=0.8) == pytest.approx(0.0)
        # at eps=0.2 both G=0.75 and G=0.25 breach, G=0 does not
        assert constraint_violation_rate(episodes, epsilon=0.2) == pytest.approx(2.0 / 3.0)

    def test_violation_is_positive_part_only(self):
        assert constraint_violation([1.0, 1.0, 1.0, 1.0], 0.12) == pytest.approx(0.0)
        assert constraint_violation([0.0, 0.0, 0.0, 100.0], 0.12) == pytest.approx(0.63)
        # Jain variant: J must stay >= epsilon
        assert constraint_violation([1.0, 1.0, 1.0, 1.0], 0.95, metric="jain") == 0.0
        assert constraint_violation([0.0, 0.0, 0.0, 100.0], 0.95, metric="jain") \
            == pytest.approx(0.95 - 0.25)

    def test_signed_safety_no_nan(self):
        r = [-50.0, -50.0, -50.0, 5.0]
        out = fairness_snapshot(r, epsilon=0.12)
        for key, val in out.items():
            assert np.isfinite(val), f"{key} not finite"


class TestProperties:
    def test_gini_monotone_in_inequality(self):
        equal = [50.0, 50.0, 50.0, 50.0]
        mild = [40.0, 50.0, 55.0, 65.0]
        harsh = [10.0, 40.0, 60.0, 90.0]
        g_equal = gini_coefficient(equal)
        g_mild = gini_coefficient(mild)
        g_harsh = gini_coefficient(harsh)
        assert g_equal < g_mild < g_harsh

    def test_gini_scale_invariant(self):
        # the Gini coefficient is scale-invariant (G(c*R) = G(R)), not
        # translation-invariant
        assert gini_coefficient([10, 20, 30, 40]) == pytest.approx(
            gini_coefficient([100, 200, 300, 400]))
        assert gini_coefficient([10, 20, 30, 40]) != pytest.approx(
            gini_coefficient([110, 120, 130, 140]))

    def test_bounds(self):
        r = [0.0, 0.0, 0.0, 100.0]
        assert 0.0 <= gini_coefficient(r) <= 1.0
        assert 0.25 <= jains_index(r) <= 1.0

    def test_aggregate_over_episodes(self):
        eps = [[10.0, 10.0, 10.0, 10.0], [0.0, 0.0, 0.0, 40.0]]
        agg = aggregate_episode_metrics(eps, epsilon=0.12)
        assert agg["social_welfare"] == pytest.approx((40.0 + 40.0) / 2)
        assert agg["gini"] == pytest.approx((0.0 + 0.75) / 2)
        assert agg["cvr"] == pytest.approx(0.5)
        assert agg["min_reward"] == pytest.approx((10.0 + 0.0) / 2)

    def test_aggregate_variation_keys(self):
        eps = [[10.0, 10.0, 10.0, 10.0], [0.0, 0.0, 0.0, 40.0]]
        agg = aggregate_episode_metrics(eps, epsilon=0.12)
        for k in ("social_welfare", "gini", "jain", "min_reward", "variance"):
            assert k + "_std" in agg and k + "_cv" in agg
            assert k + "_min" in agg and k + "_max" in agg
        # social welfare is 40 in both episodes -> zero spread, cv guarded to 0
        assert agg["social_welfare_std"] == pytest.approx(0.0)
        assert agg["social_welfare_cv"] == pytest.approx(0.0)
        assert agg["social_welfare_min"] == pytest.approx(40.0)
        assert agg["social_welfare_max"] == pytest.approx(40.0)
        # gini varies: 0.0 vs 0.75 -> std 0.375, cv = 0.375/0.375 = 1
        assert agg["gini_std"] == pytest.approx(0.375)
        assert agg["gini_cv"] == pytest.approx(1.0)

    def test_rejects_bad_input(self):
        with pytest.raises(ValueError):
            gini_coefficient([1.0, float("nan")])
        with pytest.raises(ValueError):
            constraint_violation_rate([], 0.12)
