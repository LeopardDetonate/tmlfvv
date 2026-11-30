"""Per-expiry volatility smile fitting.

Comparing a quote against a single at-the-money volatility is the obvious
first attempt and it does not work: the smile is not flat, so every wing
contract looks mispriced and the signal is worthless. On a synthetic chain
built *exactly* on a smile, a flat-vol reference flags half the book.

So the reference model here is the smile itself -- a quadratic in log-moneyness

    sigma(m) = a + b*m + c*m^2,    m = ln(K / S)

fitted per expiry by weighted least squares, with one robust reweighting pass
so that a single stale quote cannot bend the curve towards itself. Mispricing
is then the residual of a contract's own implied volatility against that
curve, measured in volatility points, which is the unit options actually trade
in.

Three parameters is a deliberate floor, not a limitation overlooked: with the
handful of liquid strikes a crypto expiry carries, a richer parameterisation
(SVI, SABR) fits the noise. The quadratic captures level, skew and convexity,
which is what the flagging logic needs.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

# A quadratic needs three points; four is the minimum that leaves any residual
# to judge the fit by.
MIN_POINTS_FOR_FIT = 4

# Huber threshold, in robust standard deviations. Points inside it keep full
# weight; beyond it, weight decays as 1/|residual| rather than being cut, so a
# merely awkward quote is softened instead of deleted.
HUBER_C = 2.5

# Iteratively reweighted least squares converges in very few passes on a
# three-parameter fit; more than this is wasted work.
ROBUST_PASSES = 4

# No single strike may drive more than this share of the fit, however large its
# open interest. Without the cap, one huge stale position becomes the curve --
# and then its own residual is zero and it can never be flagged.
MAX_WEIGHT_SHARE = 0.10

# Volatilities are clamped to a sane band; an extrapolated quadratic can go
# negative far out in the wings.
MIN_VOL, MAX_VOL = 0.05, 5.0


@dataclass(frozen=True)
class SmileFit:
    """A fitted volatility curve for one expiry."""

    expiry_label: str
    coefficients: tuple[float, float, float]  # (a, b, c) for a + b*m + c*m^2
    n_points: int
    n_downweighted: int
    rms_residual: float
    is_flat: bool  # True when there was too little data to fit a curve

    def vol_at(self, strike: float, spot: float) -> float:
        """Fitted volatility at one strike, clamped to a plausible band."""
        if strike <= 0 or spot <= 0:
            raise ValueError("strike and spot must be positive")
        m = math.log(strike / spot)
        a, b, c = self.coefficients
        return min(max(a + b * m + c * m * m, MIN_VOL), MAX_VOL)

    @property
    def atm_vol(self) -> float:
        """Level of the curve at the money (``m = 0``)."""
        return min(max(self.coefficients[0], MIN_VOL), MAX_VOL)

    @property
    def skew(self) -> float:
        """Slope in log-moneyness. Negative is the usual crypto put skew."""
        return self.coefficients[1]

    @property
    def convexity(self) -> float:
        """Curvature in log-moneyness; higher means fatter wings."""
        return self.coefficients[2]


def _weighted_polyfit(m: np.ndarray, vol: np.ndarray, weights: np.ndarray, degree: int) -> np.ndarray:
    """Weighted least-squares polynomial fit, returned lowest-order first."""
    # numpy's polyfit takes weights as 1/sigma, so pass sqrt of our weights.
    coeffs = np.polyfit(m, vol, degree, w=np.sqrt(weights))
    return coeffs[::-1]


def _evaluate(coeffs: np.ndarray, m: np.ndarray) -> np.ndarray:
    return coeffs[0] + coeffs[1] * m + coeffs[2] * m**2


def _robust_scale(residuals: np.ndarray) -> float:
    """Median absolute deviation, rescaled to a standard-deviation equivalent."""
    return float(1.4826 * np.median(np.abs(residuals - np.median(residuals))))


def cap_weight_share(weights: np.ndarray, max_share: float = MAX_WEIGHT_SHARE) -> np.ndarray:
    """Clip weights so no single point exceeds ``max_share`` of the total.

    Clipping lowers the total, which lowers the cap, so this iterates to a
    fixed point. Open interest on a crypto expiry spans several orders of
    magnitude; without the cap the fit is decided by one or two strikes.
    """
    w = np.array(weights, dtype=float)
    if w.size <= 1 or w.sum() <= 0:
        return w
    for _ in range(20):
        cap = max_share * w.sum()
        over = w > cap
        if not over.any():
            break
        w[over] = cap
    return w


def fit_smile(
    log_moneyness: np.ndarray | list[float],
    implied_vols: np.ndarray | list[float],
    weights: np.ndarray | list[float] | None = None,
    expiry_label: str = "",
) -> SmileFit:
    """Fit ``sigma(m) = a + b*m + c*m^2`` robustly.

    ``weights`` are typically open interest: a strike nobody holds should not
    get the same say as the front-month at-the-money straddle. Zero or missing
    weights fall back to an unweighted fit.

    With fewer than :data:`MIN_POINTS_FOR_FIT` points the function returns a
    *flat* fit at the weighted mean volatility rather than fitting a curve
    through noise. Callers can check :attr:`SmileFit.is_flat`.
    """
    m = np.asarray(log_moneyness, dtype=float)
    vol = np.asarray(implied_vols, dtype=float)
    if m.shape != vol.shape:
        raise ValueError("log_moneyness and implied_vols must have the same length")
    if m.size == 0:
        raise ValueError("cannot fit a smile with no points")

    if weights is None:
        w = np.ones_like(m)
    else:
        w = np.asarray(weights, dtype=float)
        if w.shape != m.shape:
            raise ValueError("weights must have the same length as the data")
        w = np.clip(w, 0.0, None)
        if w.sum() <= 0:
            w = np.ones_like(m)

    if m.size < MIN_POINTS_FOR_FIT:
        level = float(np.average(vol, weights=w))
        return SmileFit(
            expiry_label=expiry_label,
            coefficients=(level, 0.0, 0.0),
            n_points=int(m.size),
            n_downweighted=0,
            rms_residual=float(np.sqrt(np.average((vol - level) ** 2, weights=w))),
            is_flat=True,
        )

    w = cap_weight_share(w)
    coeffs = _weighted_polyfit(m, vol, w, degree=2)

    # Iteratively reweighted least squares with a Huber loss. Each pass
    # re-estimates the residual scale from the data, so a single stale quote
    # loses influence without any hand-set volatility cut-off.
    w_eff = w
    n_down = 0
    for _ in range(ROBUST_PASSES):
        residuals = vol - _evaluate(coeffs, m)
        scale = _robust_scale(residuals)
        if scale < 1e-6:
            break  # the fit already explains everything; nothing to reweight
        u = np.abs(residuals) / scale
        factor = np.where(u <= HUBER_C, 1.0, HUBER_C / np.maximum(u, 1e-12))
        candidate = w * factor
        if np.count_nonzero(candidate > 0) < MIN_POINTS_FOR_FIT:
            break
        new_coeffs = _weighted_polyfit(m, vol, candidate, degree=2)
        moved = float(np.max(np.abs(new_coeffs - coeffs)))
        coeffs, w_eff, n_down = new_coeffs, candidate, int(np.count_nonzero(factor < 1.0))
        if moved < 1e-6:
            break

    residuals = vol - _evaluate(coeffs, m)
    return SmileFit(
        expiry_label=expiry_label,
        coefficients=(float(coeffs[0]), float(coeffs[1]), float(coeffs[2])),
        n_points=int(m.size),
        n_downweighted=n_down,
        rms_residual=float(np.sqrt(np.average(residuals**2, weights=w_eff))),
        is_flat=False,
    )
