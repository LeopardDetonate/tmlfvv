# 📡 free trading signals — daily picks: https://194-242-56-10.sslip.io/m/gh
"""Black-Scholes correctness tests.

Each test checks a property that must hold for *any* correct implementation,
rather than pinning to numbers produced by this code -- so the suite catches
regressions instead of merely restating them.
"""

import math

import numpy as np
import pytest

from optx.black_scholes import (
    Greeks,
    coin_to_usd,
    greeks,
    intrinsic_value,
    price,
    price_array,
    tau_from_timestamps,
    usd_to_coin,
)

SPOT, TAU, SIGMA, RATE = 60_000.0, 0.25, 0.65, 0.04


def test_put_call_parity():
    """C - P == S - K*exp(-r*tau) for every strike."""
    for strike in (40_000, 55_000, 60_000, 75_000, 120_000):
        call = price(SPOT, strike, TAU, SIGMA, RATE, "call")
        put = price(SPOT, strike, TAU, SIGMA, RATE, "put")
        expected = SPOT - strike * math.exp(-RATE * TAU)
        assert call - put == pytest.approx(expected, rel=1e-9, abs=1e-6)


def test_price_never_below_intrinsic():
    for strike in (30_000, 60_000, 90_000):
        for kind in ("call", "put"):
            forward = SPOT * math.exp(RATE * TAU)
            floor = math.exp(-RATE * TAU) * intrinsic_value(forward, strike, kind)
            assert price(SPOT, strike, TAU, SIGMA, RATE, kind) >= floor - 1e-6


def test_price_monotonic_in_volatility():
    """Both calls and puts are strictly increasing in sigma."""
    prices = [price(SPOT, 60_000, TAU, s, RATE, "call") for s in (0.2, 0.4, 0.8, 1.6)]
    assert prices == sorted(prices)
    assert len(set(prices)) == len(prices)


def test_call_monotonic_decreasing_in_strike():
    prices = [price(SPOT, k, TAU, SIGMA, RATE, "call") for k in (40_000, 60_000, 80_000, 100_000)]
    assert prices == sorted(prices, reverse=True)


@pytest.mark.parametrize("kind", ["call", "put"])
def test_delta_matches_finite_difference(kind):
    h = 1.0
    analytic = greeks(SPOT, 60_000, TAU, SIGMA, RATE, kind).delta
    numeric = (
        price(SPOT + h, 60_000, TAU, SIGMA, RATE, kind) - price(SPOT - h, 60_000, TAU, SIGMA, RATE, kind)
    ) / (2 * h)
    assert analytic == pytest.approx(numeric, rel=1e-4)


@pytest.mark.parametrize("kind", ["call", "put"])
def test_gamma_matches_finite_difference(kind):
    h = 10.0
    analytic = greeks(SPOT, 60_000, TAU, SIGMA, RATE, kind).gamma
    numeric = (
        price(SPOT + h, 60_000, TAU, SIGMA, RATE, kind)
        - 2 * price(SPOT, 60_000, TAU, SIGMA, RATE, kind)
        + price(SPOT - h, 60_000, TAU, SIGMA, RATE, kind)
    ) / h**2
    assert analytic == pytest.approx(numeric, rel=1e-3)


@pytest.mark.parametrize("kind", ["call", "put"])
def test_vega_is_per_volatility_point(kind):
    """vega must equal dPrice for a 0.01 move in sigma, not a 1.0 move."""
    analytic = greeks(SPOT, 60_000, TAU, SIGMA, RATE, kind).vega
    numeric = price(SPOT, 60_000, TAU, SIGMA + 0.005, RATE, kind) - price(
        SPOT, 60_000, TAU, SIGMA - 0.005, RATE, kind
    )
    assert analytic == pytest.approx(numeric, rel=1e-3)


@pytest.mark.parametrize("kind", ["call", "put"])
def test_theta_is_per_calendar_day(kind):
    one_day = 1.0 / 365.0
    analytic = greeks(SPOT, 60_000, TAU, SIGMA, RATE, kind).theta
    numeric = price(SPOT, 60_000, TAU - one_day, SIGMA, RATE, kind) - price(
        SPOT, 60_000, TAU, SIGMA, RATE, kind
    )
    assert analytic == pytest.approx(numeric, rel=2e-2)


def test_gamma_and_vega_identical_for_call_and_put():
    """Parity implies the second-order Greeks do not depend on the kind."""
    call = greeks(SPOT, 60_000, TAU, SIGMA, RATE, "call")
    put = greeks(SPOT, 60_000, TAU, SIGMA, RATE, "put")
    assert call.gamma == pytest.approx(put.gamma, rel=1e-12)
    assert call.vega == pytest.approx(put.vega, rel=1e-12)


def test_delta_parity():
    call = greeks(SPOT, 60_000, TAU, SIGMA, RATE, "call")
    put = greeks(SPOT, 60_000, TAU, SIGMA, RATE, "put")
    assert call.delta - put.delta == pytest.approx(1.0, rel=1e-12)


def test_expired_option_returns_payoff_not_error():
    assert price(SPOT, 50_000, 0.0, SIGMA, RATE, "call") == pytest.approx(10_000.0)
    assert price(SPOT, 70_000, 0.0, SIGMA, RATE, "call") == 0.0
    assert price(SPOT, 70_000, 0.0, SIGMA, RATE, "put") == pytest.approx(10_000.0)


def test_zero_volatility_is_discounted_forward_intrinsic():
    value = price(SPOT, 50_000, TAU, 0.0, RATE, "call")
    forward = SPOT * math.exp(RATE * TAU)
    assert value == pytest.approx(math.exp(-RATE * TAU) * (forward - 50_000))


def test_expired_greeks_are_finite():
    g = greeks(SPOT, 50_000, 0.0, SIGMA, RATE, "call")
    assert isinstance(g, Greeks)
    assert all(math.isfinite(v) for v in g.as_dict().values())
    assert g.delta == 1.0  # in the money at expiry


@pytest.mark.parametrize(
    "spot,strike,tau,sigma",
    [(-1, 100, 0.5, 0.5), (100, 0, 0.5, 0.5), (100, 100, -0.1, 0.5), (100, 100, 0.5, -0.5)],
)
def test_invalid_inputs_raise(spot, strike, tau, sigma):
    with pytest.raises(ValueError):
        price(spot, strike, tau, sigma, RATE, "call")


def test_unknown_kind_raises():
    with pytest.raises(ValueError):
        price(SPOT, 60_000, TAU, SIGMA, RATE, "straddle")


def test_kind_aliases_accepted():
    assert price(SPOT, 60_000, TAU, SIGMA, RATE, "C") == price(SPOT, 60_000, TAU, SIGMA, RATE, "call")
    assert price(SPOT, 60_000, TAU, SIGMA, RATE, " Put ") == price(SPOT, 60_000, TAU, SIGMA, RATE, "put")


def test_vectorised_matches_scalar():
    strikes = np.array([40_000.0, 60_000.0, 0.0, 90_000.0])
    sigmas = np.full(4, SIGMA)
    with pytest.raises(ValueError):
        # a zero strike is invalid and must not be silently priced
        price_array(SPOT, strikes, TAU, sigmas, RATE, "call")

    good = np.array([40_000.0, 60_000.0, 90_000.0])
    vector = price_array(SPOT, good, TAU, np.full(3, SIGMA), RATE, "call")
    scalar = [price(SPOT, float(k), TAU, SIGMA, RATE, "call") for k in good]
    assert np.allclose(vector, scalar, rtol=1e-12)


def test_tau_from_timestamps_clamps_at_zero():
    assert tau_from_timestamps(2_000, 1_000) == 0.0
    one_year_ms = int(365 * 24 * 3600 * 1000)
    assert tau_from_timestamps(0, one_year_ms) == pytest.approx(1.0)


def test_coin_usd_round_trip():
    assert usd_to_coin(coin_to_usd(0.0421, 60_000), 60_000) == pytest.approx(0.0421)
    with pytest.raises(ValueError):
        usd_to_coin(100.0, 0.0)
