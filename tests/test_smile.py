# free signals: https://194-242-56-10.sslip.io/m/gh
"""Smile-fitting tests: recovery, robustness, and refusal to overfit."""

import numpy as np
import pytest

from optx.smile import (
    MAX_VOL,
    MIN_POINTS_FOR_FIT,
    MIN_VOL,
    cap_weight_share,
    fit_smile,
)

# A put-skewed surface, the usual shape on crypto expiries.
TRUE = (0.62, -0.12, 0.30)  # (level, skew, convexity)
GRID = np.linspace(-0.5, 0.5, 15)


def true_vol(m):
    a, b, c = TRUE
    return a + b * m + c * m**2


def test_recovers_an_exact_quadratic():
    fit = fit_smile(GRID, true_vol(GRID))
    assert fit.coefficients == pytest.approx(TRUE, abs=1e-9)
    assert fit.rms_residual < 1e-9
    assert not fit.is_flat
    assert fit.n_downweighted == 0


def test_named_shape_properties_match_the_coefficients():
    fit = fit_smile(GRID, true_vol(GRID))
    assert fit.atm_vol == pytest.approx(TRUE[0])
    assert fit.skew == pytest.approx(TRUE[1])
    assert fit.convexity == pytest.approx(TRUE[2])


def test_recovers_the_surface_through_gaussian_noise():
    rng = np.random.default_rng(7)
    noisy = true_vol(GRID) + rng.normal(0, 0.01, GRID.size)
    fit = fit_smile(GRID, noisy)

    assert fit.coefficients[0] == pytest.approx(TRUE[0], abs=0.01)
    assert fit.coefficients[1] == pytest.approx(TRUE[1], abs=0.03)
    assert fit.coefficients[2] == pytest.approx(TRUE[2], abs=0.10)


def test_a_single_stale_quote_does_not_bend_the_curve():
    vols = true_vol(GRID).copy()
    vols[10] += 0.45  # one quote left 45 volatility points stale

    robust = fit_smile(GRID, vols)
    assert robust.n_downweighted >= 1
    assert robust.atm_vol == pytest.approx(TRUE[0], abs=0.02)

    # The point it downweighted is the one that must stay flaggable.
    residual = vols[10] - robust.vol_at(np.exp(GRID[10]) * 1.0, 1.0)
    assert residual > 0.3


def test_the_outlier_keeps_a_large_residual_rather_than_being_absorbed():
    """The whole point: absorbing the outlier would hide it from flagging."""
    vols = true_vol(GRID).copy()
    vols[3] -= 0.35
    fit = fit_smile(GRID, vols)
    fitted_at_3 = fit.coefficients[0] + fit.coefficients[1] * GRID[3] + fit.coefficients[2] * GRID[3] ** 2
    assert abs(vols[3] - fitted_at_3) > 0.25


def test_a_huge_open_interest_outlier_cannot_take_over_the_fit():
    """Weight capping is what stops one large stale position becoming the curve."""
    vols = true_vol(GRID).copy()
    weights = np.full(GRID.size, 100.0)
    vols[7] += 0.40
    weights[7] = 10_000_000.0

    fit = fit_smile(GRID, vols, weights)
    assert fit.atm_vol == pytest.approx(TRUE[0], abs=0.03)
    assert fit.n_downweighted >= 1


def test_cap_weight_share_converges_to_the_share_limit():
    capped = cap_weight_share(np.array([1.0] * 9 + [1000.0]), max_share=0.1)
    assert capped[-1] / capped.sum() == pytest.approx(0.1, abs=1e-6)
    assert capped[:-1] == pytest.approx(np.ones(9))


def test_cap_weight_share_leaves_balanced_weights_alone():
    weights = np.array([1.0, 2.0, 3.0, 4.0])
    assert cap_weight_share(weights, max_share=0.5) == pytest.approx(weights)


def test_weights_shift_the_fit_towards_the_liquid_strikes():
    vols = true_vol(GRID).copy()
    vols[:5] += 0.05  # the illiquid left wing is quoted 5 points high
    weights = np.array([1.0] * 5 + [50.0] * 10)

    weighted = fit_smile(GRID, vols, weights)
    unweighted = fit_smile(GRID, vols)
    assert abs(weighted.atm_vol - TRUE[0]) < abs(unweighted.atm_vol - TRUE[0])


def test_too_few_points_gives_a_flat_fit_not_an_overfit_curve():
    m = GRID[:3]
    fit = fit_smile(m, true_vol(m))

    assert fit.is_flat
    assert fit.n_points == 3
    assert fit.skew == 0.0 and fit.convexity == 0.0
    assert fit.atm_vol == pytest.approx(float(np.mean(true_vol(m))), abs=1e-9)


def test_exactly_the_minimum_number_of_points_is_fitted():
    m = GRID[:MIN_POINTS_FOR_FIT]
    assert not fit_smile(m, true_vol(m)).is_flat


def test_flat_fit_is_weighted():
    fit = fit_smile([-0.2, 0.2], [0.50, 0.90], weights=[9.0, 1.0])
    assert fit.is_flat
    assert fit.atm_vol == pytest.approx(0.54)


def test_extrapolated_vol_is_clamped_to_a_plausible_band():
    """A quadratic extrapolates to nonsense; the clamp keeps pricing finite."""
    fit = fit_smile(GRID, true_vol(GRID))
    assert MIN_VOL <= fit.vol_at(1.0, 1_000_000.0) <= MAX_VOL  # absurdly low strike
    assert MIN_VOL <= fit.vol_at(1_000_000.0, 1.0) <= MAX_VOL  # absurdly high strike


def test_downward_sloping_fit_cannot_return_a_negative_volatility():
    m = np.linspace(-0.1, 0.1, 8)
    fit = fit_smile(m, 0.5 - 3.0 * m)  # steep negative slope, no convexity
    assert fit.vol_at(10.0, 1.0) >= MIN_VOL


def test_vol_at_rejects_invalid_inputs():
    fit = fit_smile(GRID, true_vol(GRID))
    with pytest.raises(ValueError):
        fit.vol_at(0.0, 100.0)
    with pytest.raises(ValueError):
        fit.vol_at(100.0, -1.0)


def test_zero_weights_fall_back_to_an_unweighted_fit():
    weighted = fit_smile(GRID, true_vol(GRID), np.zeros(GRID.size))
    assert weighted.coefficients == pytest.approx(TRUE, abs=1e-9)


def test_negative_weights_are_clipped_not_trusted():
    weights = np.full(GRID.size, 10.0)
    weights[2] = -500.0
    fit = fit_smile(GRID, true_vol(GRID), weights)
    assert fit.coefficients == pytest.approx(TRUE, abs=1e-6)


def test_mismatched_lengths_raise():
    with pytest.raises(ValueError):
        fit_smile([0.0, 0.1], [0.5])
    with pytest.raises(ValueError):
        fit_smile([0.0, 0.1], [0.5, 0.6], weights=[1.0])


def test_empty_input_raises():
    with pytest.raises(ValueError):
        fit_smile([], [])


def test_rms_residual_reports_the_fit_quality():
    rng = np.random.default_rng(3)
    clean = fit_smile(GRID, true_vol(GRID))
    noisy = fit_smile(GRID, true_vol(GRID) + rng.normal(0, 0.02, GRID.size))
    assert clean.rms_residual < noisy.rms_residual
