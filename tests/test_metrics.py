"""Plan step 3: metrics and calibration on synthetic data with known answers."""

import numpy as np
import pytest

import calibrate
import metrics
from conditions import top_and_margin


def _binary(rng, n, temperature=1.0):
    """Labels drawn from p; the reported probabilities are p with its logit multiplied by `temperature`."""
    z = rng.normal(0, 1.5, size=n)
    y = (rng.uniform(size=n) >= 1 / (1 + np.exp(-z))).astype(int)  # class 0 is positive
    q = 1 / (1 + np.exp(-z * temperature))
    return np.column_stack([q, 1 - q]), y


def _gain(kind, calib, test):
    params = calibrate.fit(kind, *calib)
    probs, y = test
    return float(np.mean(metrics.log_loss(probs, y) - metrics.log_loss(calibrate.apply(params, probs), y)))


@pytest.mark.parametrize("kind", ["temperature", "platt"])
def test_log_loss_gain_is_zero_when_calibrated_and_positive_when_not(kind):
    rng = np.random.default_rng(1)
    assert _gain(kind, _binary(rng, 20000), _binary(rng, 20000)) == pytest.approx(0, abs=0.001)
    assert _gain(kind, _binary(rng, 5000, 2.5), _binary(rng, 5000, 2.5)) > 0.05


@pytest.mark.parametrize("binning", ["mass", "width"])
def test_ece_variants(binning):
    rng = np.random.default_rng(2)
    good, over = _binary(rng, 20000), _binary(rng, 20000, 2.5)
    for positive in (None, 0):
        for debias in (False, True):
            kw = dict(binning=binning, debias=debias, positive=positive)
            assert metrics.ece(*good, **kw) < 0.02
            assert metrics.ece(*over, **kw) > 0.05


def test_debiasing_removes_small_sample_bias():
    rng = np.random.default_rng(3)
    draws = [_binary(rng, 200) for _ in range(200)]
    plug_in = np.mean([metrics.ece(*d, positive=0) for d in draws])
    debiased = np.mean([metrics.ece(*d, positive=0, debias=True) for d in draws])
    assert debiased < 0.6 * plug_in


# 3 items x 3 conditions x 2 options
FLIPS = np.array([
    [[0.9, 0.1], [0.8, 0.2], [0.2, 0.8]],          # third condition flips
    [[0.9, 0.1], [0.499, 0.501], [0.9, 0.1]],      # flip with a margin inside the noise floor
    [[0.3, 0.7], [0.3, 0.7], [0.3, 0.7]],          # unanimous
])


def test_disagreement_counts_are_exact():
    eps = 0.01
    np.testing.assert_allclose(metrics.pairwise_disagreement(FLIPS, eps), [2 / 3, 0, 0])
    np.testing.assert_allclose(metrics.flip_rate_vs_reference(FLIPS, eps), [0.5, 0, 0])
    np.testing.assert_array_equal(metrics.unanimous(FLIPS, eps), [False, True, True])
    np.testing.assert_allclose(metrics.probability_drift(FLIPS), [0.4, 0.2005, 0])
    np.testing.assert_allclose(metrics.pairwise_disagreement(FLIPS, 0.0), [2 / 3, 2 / 3, 0])


def test_margin_matches_run_grid_definition():
    p = np.random.default_rng(4).dirichlet(np.ones(5), size=20)
    np.testing.assert_allclose(metrics.margin(p), [top_and_margin(list(row))[1] for row in p])


def test_bootstrap_coverage_with_clusters():
    rng = np.random.default_rng(5)
    groups = np.repeat(np.arange(100), 4)
    hits = 0
    for sim in range(300):
        x = rng.normal(size=100)[groups] + rng.normal(size=400)
        lo, hi = metrics.percentile_interval(
            metrics.bootstrap_replicates(lambda i: x[i].mean(), groups, n_boot=400, seed=sim))
        hits += lo <= 0 <= hi
    assert 0.91 <= hits / 300 <= 0.98


def test_bootstrap_keeps_groups_whole_pairs_and_resamples_both_pools():
    groups = np.repeat(["a", "b", "c"], 2)
    calib_groups = np.repeat(["d", "e"], 3)
    seen = []

    def stat(test_idx, calib_idx):
        seen.append((test_idx, calib_idx))
        return 0.0

    metrics.bootstrap_replicates(stat, groups, calib_groups, n_boot=50, seed=1)
    for test_idx, calib_idx in seen:
        assert len(test_idx) == 6 and len(calib_idx) == 6
        assert all(np.sum(test_idx == i) == np.sum(test_idx == i + 1) for i in (0, 2, 4))
    assert len({tuple(c) for _, c in seen}) > 1
    x = np.arange(6.0)
    paired = metrics.bootstrap_replicates(lambda i: (x[i] + 1).mean() - x[i].mean(), groups, n_boot=50)
    np.testing.assert_allclose(paired, 1.0)


def test_p_values_holm_and_verdicts():
    reps = np.array([0.0, 1.0, 2.0, 3.0])
    assert metrics.p_value_at_least(reps, 1.0) == pytest.approx(2 / 5)
    assert metrics.p_value_below(reps, 2.0) == pytest.approx(3 / 5)
    np.testing.assert_allclose(metrics.holm([0.01, 0.04, 0.03, 0.005]), [0.03, 0.06, 0.06, 0.02])
    np.testing.assert_allclose(metrics.holm([0.6, 0.7]), [1.0, 1.0])
    assert metrics.verdict(0.01, (0.02, 0.04), 0.01) == "supported"
    assert metrics.verdict(0.9, (0.0, 0.005), 0.01) == "refuted"
    assert metrics.verdict(0.2, (0.0, 0.02), 0.01) == "inconclusive"
    assert metrics.verdict(0.9, (0.006, 0.01), 0.005, non_inferiority=True) == "refuted"
    assert metrics.verdict(0.2, (0.0, 0.01), 0.005, non_inferiority=True) == "inconclusive"
