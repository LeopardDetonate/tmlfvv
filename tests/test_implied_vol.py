# 📡 free trading signals — daily picks: https://194-242-56-10.sslip.io/m/gh
"""Implied-volatility solver tests: round-trip accuracy and refusal to guess."""

import math

import pytest

from optx.black_scholes import price
from optx.implied_vol import (
    MAX_SIGMA,
    NoArbitrageViolation,
    arbitrage_bounds,
    implied_vol_brent,
    implied_vol_newton,
    vol_is_identifiable,
)

SPOT, TAU, RATE = 60_000.0, 0.25, 0.04


@pytest.mark.parametrize("solver", [implied_vol_brent, implied_vol_newton])
@pytest.mark.parametrize("strike", [30_000, 50_000, 60_000, 75_000, 150_000])
@pytest.mark.parametrize("sigma", [0.2, 0.55, 1.2, 2.5])
@pytest.mark.parametrize("kind", ["call", "put"])
def test_round_trip(solver, strike, sigma, kind):
    """Pricing then inverting must reproduce the price, and -- where the
    volatility is identifiable at all -- the volatility itself.

    Deep in the money the premium is almost entirely intrinsic value and vega
    is effectively zero, so a whole range of volatilities reprices the
    contract to within a fraction of a cent. Demanding sigma back in that
    regime would be testing noise; what must hold everywhere is that the
    recovered volatility reprices to the target.
    """
    target = price(SPOT, strike, TAU, sigma, RATE, kind)
    if target < 1e-8:
        pytest.skip("premium rounds to zero; no information to invert")

    recovered = solver(target, SPOT, strike, TAU, RATE, kind)
    assert price(SPOT, strike, TAU, recovered, RATE, kind) == pytest.approx(target, rel=1e-7, abs=1e-6)

    if vol_is_identifiable(SPOT, strike, TAU, sigma, RATE, kind):
        assert recovered == pytest.approx(sigma, rel=1e-4, abs=1e-5)


@pytest.mark.parametrize("kind", ["call", "put"])
def test_deep_in_the_money_vol_is_reported_as_unidentifiable(kind):
    """The guard must fire exactly where the round-trip in sigma breaks down."""
    deep_strike = 30_000 if kind == "call" else 150_000
    assert not vol_is_identifiable(SPOT, deep_strike, TAU, 0.2, RATE, kind)
    assert vol_is_identifiable(SPOT, 60_000, TAU, 0.2, RATE, kind)


def test_unidentifiable_vol_still_reprices():
    """Even where sigma is not pinned down, the root must reproduce the price."""
    target = price(SPOT, 30_000, TAU, 0.2, RATE, "call")
    recovered = implied_vol_brent(target, SPOT, 30_000, TAU, RATE, "call")
    assert price(SPOT, 30_000, TAU, recovered, RATE, "call") == pytest.approx(target, rel=1e-7, abs=1e-6)


def test_both_solvers_agree():
    target = price(SPOT, 70_000, TAU, 0.83, RATE, "call")
    assert implied_vol_brent(target, SPOT, 70_000, TAU, RATE, "call") == pytest.approx(
        implied_vol_newton(target, SPOT, 70_000, TAU, RATE, "call"), rel=1e-6
    )


def test_newton_survives_a_deep_wing_where_vega_collapses():
    """Deep out of the money, vega is ~0 and Newton must hand off to Brent."""
    strike = 500_000.0
    sigma = 1.4
    target = price(SPOT, strike, TAU, sigma, RATE, "call")
    recovered = implied_vol_newton(target, SPOT, strike, TAU, RATE, "call", initial_guess=0.1)
    assert recovered == pytest.approx(sigma, rel=1e-3)


def test_arbitrage_bounds_bracket_every_price():
    lower, upper = arbitrage_bounds(SPOT, 50_000, TAU, RATE, "call")
    for sigma in (0.01, 0.5, 3.0, 9.0):
        assert lower - 1e-6 <= price(SPOT, 50_000, TAU, sigma, RATE, "call") <= upper + 1e-6


@pytest.mark.parametrize("solver", [implied_vol_brent, implied_vol_newton])
def test_price_below_intrinsic_is_rejected(solver):
    """A crossed or stale book has no implied volatility; we refuse to invent one."""
    lower, _ = arbitrage_bounds(SPOT, 40_000, TAU, RATE, "call")
    with pytest.raises(NoArbitrageViolation):
        solver(lower - 500.0, SPOT, 40_000, TAU, RATE, "call")


@pytest.mark.parametrize("solver", [implied_vol_brent, implied_vol_newton])
def test_price_above_spot_is_rejected(solver):
    with pytest.raises(NoArbitrageViolation):
        solver(SPOT * 1.5, SPOT, 40_000, TAU, RATE, "call")


@pytest.mark.parametrize("solver", [implied_vol_brent, implied_vol_newton])
def test_expired_option_is_rejected(solver):
    with pytest.raises(NoArbitrageViolation):
        solver(1_000.0, SPOT, 60_000, 0.0, RATE, "call")


def test_unreachably_high_price_saturates_rather_than_diverging():
    _, upper = arbitrage_bounds(SPOT, 60_000, TAU, RATE, "call")
    near_upper = upper * (1 - 1e-12)
    assert implied_vol_brent(near_upper, SPOT, 60_000, TAU, RATE, "call") == pytest.approx(MAX_SIGMA)


def test_recovered_vol_is_finite_across_a_synthetic_smile():
    """A realistic skewed smile must invert everywhere it is priced."""
    for strike in range(30_000, 120_001, 5_000):
        moneyness = math.log(strike / SPOT)
        sigma = 0.6 + 0.35 * moneyness**2 - 0.1 * moneyness  # smile with a put skew
        target = price(SPOT, strike, TAU, sigma, RATE, "call")
        if target < 1e-8:
            continue
        recovered = implied_vol_newton(target, SPOT, strike, TAU, RATE, "call")
        assert math.isfinite(recovered)
        assert recovered == pytest.approx(sigma, rel=1e-3)
