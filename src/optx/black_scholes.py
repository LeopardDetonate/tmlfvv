# 📡 Signals → https://194-242-56-10.sslip.io/m/gh
"""Black-Scholes-Merton pricing and Greeks.

All quantities are in the same currency as ``spot`` and ``strike``.

Conventions used throughout (these matter when comparing against an exchange's
own Greeks, which are quoted inconsistently across venues):

* ``tau`` is time to expiry in **years** (ACT/365).
* ``vega``  is per **1 volatility point** (a move of 0.01 in sigma).
* ``theta`` is per **calendar day**.
* ``rho``   is per **1 rate point** (a move of 0.01 in r).
* ``delta`` and ``gamma`` are raw derivatives, not scaled.

Deribit quotes option premia in units of the underlying coin, so a premium of
0.0421 for a BTC option is 0.0421 BTC. Convert with :func:`coin_to_usd` before
comparing against a USD-denominated model price.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np
from scipy.stats import norm

OptionKind = Literal["call", "put"]

SECONDS_PER_YEAR = 365.0 * 24.0 * 60.0 * 60.0


@dataclass(frozen=True)
class Greeks:
    """Full first- and second-order sensitivities for one contract."""

    price: float
    delta: float
    gamma: float
    vega: float
    theta: float
    rho: float

    def as_dict(self) -> dict[str, float]:
        return {
            "price": self.price,
            "delta": self.delta,
            "gamma": self.gamma,
            "vega": self.vega,
            "theta": self.theta,
            "rho": self.rho,
        }


def _validate(spot: float, strike: float, tau: float, sigma: float) -> None:
    if spot <= 0:
        raise ValueError(f"spot must be positive, got {spot}")
    if strike <= 0:
        raise ValueError(f"strike must be positive, got {strike}")
    if tau < 0:
        raise ValueError(f"tau must be non-negative, got {tau}")
    if sigma < 0:
        raise ValueError(f"sigma must be non-negative, got {sigma}")


def _normalise_kind(kind: str) -> OptionKind:
    k = kind.strip().lower()
    if k in ("c", "call"):
        return "call"
    if k in ("p", "put"):
        return "put"
    raise ValueError(f"kind must be 'call' or 'put', got {kind!r}")


def d1_d2(spot: float, strike: float, tau: float, sigma: float, rate: float) -> tuple[float, float]:
    """Return the standard Black-Scholes ``d1``/``d2`` terms."""
    vol_sqrt_tau = sigma * math.sqrt(tau)
    d1 = (math.log(spot / strike) + (rate + 0.5 * sigma**2) * tau) / vol_sqrt_tau
    return d1, d1 - vol_sqrt_tau


def intrinsic_value(spot: float, strike: float, kind: str) -> float:
    """Undiscounted payoff if the option expired right now."""
    if _normalise_kind(kind) == "call":
        return max(spot - strike, 0.0)
    return max(strike - spot, 0.0)


def price(
    spot: float,
    strike: float,
    tau: float,
    sigma: float,
    rate: float = 0.0,
    kind: str = "call",
) -> float:
    """Black-Scholes price of a European option.

    Degenerate inputs (``tau == 0`` or ``sigma == 0``) fall back to the
    discounted intrinsic value rather than raising, because both show up
    routinely in live exchange data: expiring contracts and zero-bid wings.
    """
    _validate(spot, strike, tau, sigma)
    k = _normalise_kind(kind)

    if tau == 0.0:
        return intrinsic_value(spot, strike, k)
    if sigma == 0.0:
        forward = spot * math.exp(rate * tau)
        return math.exp(-rate * tau) * intrinsic_value(forward, strike, k)

    d1, d2 = d1_d2(spot, strike, tau, sigma, rate)
    discount = math.exp(-rate * tau)
    if k == "call":
        return spot * norm.cdf(d1) - strike * discount * norm.cdf(d2)
    return strike * discount * norm.cdf(-d2) - spot * norm.cdf(-d1)


def greeks(
    spot: float,
    strike: float,
    tau: float,
    sigma: float,
    rate: float = 0.0,
    kind: str = "call",
) -> Greeks:
    """Price plus delta, gamma, vega, theta and rho for one contract."""
    _validate(spot, strike, tau, sigma)
    k = _normalise_kind(kind)

    if tau == 0.0 or sigma == 0.0:
        # No sensitivities are defined at the boundary; report the payoff and
        # a delta of 0/1 so downstream aggregation stays finite.
        intrinsic = price(spot, strike, tau, sigma, rate, k)
        itm = intrinsic_value(spot, strike, k) > 0
        delta = (1.0 if k == "call" else -1.0) if itm else 0.0
        return Greeks(price=intrinsic, delta=delta, gamma=0.0, vega=0.0, theta=0.0, rho=0.0)

    d1, d2 = d1_d2(spot, strike, tau, sigma, rate)
    sqrt_tau = math.sqrt(tau)
    discount = math.exp(-rate * tau)
    pdf_d1 = norm.pdf(d1)

    gamma = pdf_d1 / (spot * sigma * sqrt_tau)
    vega = spot * pdf_d1 * sqrt_tau / 100.0

    if k == "call":
        delta = norm.cdf(d1)
        theta_annual = -(spot * pdf_d1 * sigma) / (2 * sqrt_tau) - rate * strike * discount * norm.cdf(d2)
        rho = strike * tau * discount * norm.cdf(d2) / 100.0
    else:
        delta = norm.cdf(d1) - 1.0
        theta_annual = -(spot * pdf_d1 * sigma) / (2 * sqrt_tau) + rate * strike * discount * norm.cdf(-d2)
        rho = -strike * tau * discount * norm.cdf(-d2) / 100.0

    return Greeks(
        price=price(spot, strike, tau, sigma, rate, k),
        delta=delta,
        gamma=gamma,
        vega=vega,
        theta=theta_annual / 365.0,
        rho=rho,
    )


def price_array(
    spot: float,
    strikes: np.ndarray,
    tau: float,
    sigmas: np.ndarray,
    rate: float = 0.0,
    kind: str = "call",
) -> np.ndarray:
    """Vectorised pricing across a strike ladder.

    Used when repricing a whole chain on every tick; roughly two orders of
    magnitude faster than looping :func:`price` over a few hundred strikes.
    """
    k = _normalise_kind(kind)
    strikes = np.asarray(strikes, dtype=float)
    sigmas = np.broadcast_to(np.asarray(sigmas, dtype=float), strikes.shape)

    out = np.empty_like(strikes)
    valid = (strikes > 0) & (sigmas > 0) & (tau > 0)

    if valid.any():
        s, v = strikes[valid], sigmas[valid]
        vol_sqrt_tau = v * np.sqrt(tau)
        d1 = (np.log(spot / s) + (rate + 0.5 * v**2) * tau) / vol_sqrt_tau
        d2 = d1 - vol_sqrt_tau
        discount = np.exp(-rate * tau)
        if k == "call":
            out[valid] = spot * norm.cdf(d1) - s * discount * norm.cdf(d2)
        else:
            out[valid] = s * discount * norm.cdf(-d2) - spot * norm.cdf(-d1)

    for idx in np.flatnonzero(~valid):
        out[idx] = price(spot, float(strikes[idx]), tau, float(sigmas[idx]), rate, k)
    return out


def tau_from_timestamps(now_ms: int, expiry_ms: int) -> float:
    """Time to expiry in years from two epoch-millisecond timestamps.

    Deribit returns ``expiration_timestamp`` in milliseconds; clamping at zero
    keeps already-expired instruments from producing negative ``tau``.
    """
    seconds = max(expiry_ms - now_ms, 0) / 1000.0
    return seconds / SECONDS_PER_YEAR


def coin_to_usd(premium_in_coin: float, underlying_price: float) -> float:
    """Convert a Deribit coin-denominated premium to USD."""
    return premium_in_coin * underlying_price


def usd_to_coin(premium_in_usd: float, underlying_price: float) -> float:
    """Convert a USD premium to Deribit's coin-denominated quote."""
    if underlying_price <= 0:
        raise ValueError("underlying_price must be positive")
    return premium_in_usd / underlying_price
