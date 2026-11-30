"""Implied-volatility solvers.

Two solvers are provided because they fail in different places:

* :func:`implied_vol_brent` brackets a root and cannot diverge, but needs the
  target price to lie inside the no-arbitrage bounds.
* :func:`implied_vol_newton` converges in a handful of iterations near the
  money, and is what the chain builder uses first; it falls back to Brent when
  vega collapses in the deep wings.
"""

from __future__ import annotations

import math

from scipy.optimize import brentq

from .black_scholes import _normalise_kind, greeks, intrinsic_value, price

# Beyond this the quote is noise, not information: 1000% annualised.
MAX_SIGMA = 10.0
MIN_SIGMA = 1e-6

# Below this vega (USD per volatility point) the premium barely responds to
# volatility at all, so the implied volatility is not identifiable from the
# price: deep in-the-money contracts are almost pure intrinsic value, and any
# sigma over a wide range reprices them to within a cent. The solvers still
# return a root, but callers should treat it as unreliable -- see
# :func:`vol_is_identifiable`.
MIN_IDENTIFIABLE_VEGA_USD = 1e-3


class NoArbitrageViolation(ValueError):
    """Raised when a target price cannot be produced by any volatility."""


def arbitrage_bounds(spot: float, strike: float, tau: float, rate: float, kind: str) -> tuple[float, float]:
    """Lowest and highest price attainable by a European option.

    A quote outside these bounds has no implied volatility at all -- it is a
    stale or crossed book, and the chain builder drops it rather than guessing.
    """
    k = _normalise_kind(kind)
    discount = math.exp(-rate * tau)
    forward = spot * math.exp(rate * tau)
    lower = discount * intrinsic_value(forward, strike, k)
    upper = spot if k == "call" else strike * discount
    return lower, upper


def implied_vol_brent(
    target_price: float,
    spot: float,
    strike: float,
    tau: float,
    rate: float = 0.0,
    kind: str = "call",
) -> float:
    """Implied volatility by bracketed root finding. Always converges or raises."""
    if tau <= 0:
        raise NoArbitrageViolation("cannot imply a volatility from an expired option")

    lower, upper = arbitrage_bounds(spot, strike, tau, rate, kind)
    # A tiny tolerance absorbs floating-point noise at the boundary.
    tol = 1e-10 * max(spot, 1.0)
    if target_price < lower - tol or target_price > upper + tol:
        raise NoArbitrageViolation(
            f"price {target_price:.6f} outside no-arbitrage bounds [{lower:.6f}, {upper:.6f}]"
        )

    def objective(sigma: float) -> float:
        return price(spot, strike, tau, sigma, rate, kind) - target_price

    lo_val = objective(MIN_SIGMA)
    hi_val = objective(MAX_SIGMA)
    if lo_val > 0:
        return MIN_SIGMA
    if hi_val < 0:
        return MAX_SIGMA
    return float(brentq(objective, MIN_SIGMA, MAX_SIGMA, xtol=1e-8, maxiter=100))


def implied_vol_newton(
    target_price: float,
    spot: float,
    strike: float,
    tau: float,
    rate: float = 0.0,
    kind: str = "call",
    initial_guess: float = 0.8,
    max_iter: int = 40,
    tol: float = 1e-8,
) -> float:
    """Implied volatility by Newton-Raphson, falling back to Brent.

    ``initial_guess`` defaults to 80%, which is a sane starting point for BTC
    and ETH options; equity-style 20% guesses take noticeably more iterations
    on crypto surfaces.
    """
    if tau <= 0:
        raise NoArbitrageViolation("cannot imply a volatility from an expired option")

    sigma = max(initial_guess, MIN_SIGMA)
    for _ in range(max_iter):
        g = greeks(spot, strike, tau, sigma, rate, kind)
        diff = g.price - target_price
        if abs(diff) < tol:
            return sigma
        # vega is reported per volatility point, so rescale to per unit sigma.
        vega_per_unit = g.vega * 100.0
        if vega_per_unit < 1e-8:
            break  # flat in sigma here; Newton would step to infinity
        step = diff / vega_per_unit
        sigma_next = sigma - step
        if not math.isfinite(sigma_next) or sigma_next <= MIN_SIGMA or sigma_next >= MAX_SIGMA:
            break
        sigma = sigma_next

    return implied_vol_brent(target_price, spot, strike, tau, rate, kind)


def vol_is_identifiable(
    spot: float,
    strike: float,
    tau: float,
    sigma: float,
    rate: float = 0.0,
    kind: str = "call",
    min_vega: float = MIN_IDENTIFIABLE_VEGA_USD,
) -> bool:
    """Whether a price actually pins down a volatility at this point.

    Root finding on a flat function succeeds numerically and means nothing
    financially. Checking vega before trusting an implied volatility is what
    stops a deep in-the-money quote from contributing a garbage number to a
    volatility surface.
    """
    from .black_scholes import greeks  # local import keeps the module import-light

    if tau <= 0:
        return False
    return greeks(spot, strike, tau, sigma, rate, kind).vega >= min_vega
