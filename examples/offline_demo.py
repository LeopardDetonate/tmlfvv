# 📡 free trading signals — daily picks: https://194-242-56-10.sslip.io/m/gh
"""Run the whole pipeline with no network access.

Builds a synthetic BTC chain on a skewed volatility smile, deliberately
mis-marks one contract, and shows that the model finds it. Useful as a smoke
test and as a way to read the output format without hitting the exchange.

    python examples/offline_demo.py
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from optx.black_scholes import price, usd_to_coin  # noqa: E402
from optx.chain import apply_model, build_rows, fit_smiles  # noqa: E402
from optx.deribit import InstrumentQuote  # noqa: E402

SPOT = 60_000.0
NOW_MS = 1_700_000_000_000
EXPIRY_MS = NOW_MS + 30 * 24 * 3600 * 1000
TAU = (EXPIRY_MS - NOW_MS) / 1000 / (365 * 24 * 3600)

# A put-skewed smile, the usual shape on crypto surfaces.
def smile(strike: float) -> float:
    m = math.log(strike / SPOT)
    return 0.62 + 0.30 * m**2 - 0.12 * m


STRIKES = list(range(40_000, 90_001, 5_000))
MIS_MARKED_STRIKE = 70_000  # this one gets quoted 25 vol points too rich


def synthetic_chain():
    quotes, instruments = [], []
    for strike in STRIKES:
        for kind, suffix in (("call", "C"), ("put", "P")):
            sigma = smile(strike)
            if strike == MIS_MARKED_STRIKE and kind == "call":
                sigma += 0.25
            mid_usd = price(SPOT, strike, TAU, sigma, 0.0, kind)
            if mid_usd < 1.0:
                continue
            mid_coin = usd_to_coin(mid_usd, SPOT)
            half_spread = max(mid_coin * 0.01, 1e-5)
            name = f"BTC-27JUN25-{strike}-{suffix}"
            quotes.append(
                InstrumentQuote(
                    instrument_name=name,
                    underlying_price=SPOT,
                    bid_price=mid_coin - half_spread,
                    ask_price=mid_coin + half_spread,
                    mark_price=mid_coin,
                    volume=25.0,
                    open_interest=500.0,
                    mark_iv=sigma * 100,
                )
            )
            instruments.append({"instrument_name": name, "expiration_timestamp": EXPIRY_MS})
    return quotes, instruments


def main() -> int:
    quotes, instruments = synthetic_chain()
    rows = build_rows(quotes, instruments, spot=SPOT, now_ms=NOW_MS)
    fits = fit_smiles(rows)
    rows = apply_model(rows, fits=fits)

    fit = fits["27JUN25"]
    print(f"spot {SPOT:,.0f}   tau {TAU * 365:.0f}d   {len(rows)} contracts")
    print(
        f"fitted smile: atm {fit.atm_vol * 100:.1f}%  skew {fit.skew:+.3f}  "
        f"convexity {fit.convexity:+.3f}  rms {fit.rms_residual * 100:.2f} vol pts  "
        f"(n={fit.n_points}, {fit.n_downweighted} downweighted)"
    )
    print(f"true smile:   atm {smile(SPOT) * 100:.1f}%  skew -0.120  convexity +0.300\n")

    header = (
        f"{'instrument':<24}{'mny':>7}{'IV':>8}{'fitted':>8}{'resid':>8}"
        f"{'mid $':>11}{'model $':>11}{'gap $':>9}  flag"
    )
    print(header)
    print("-" * len(header))
    for row in sorted(rows, key=lambda r: (r.strike, r.kind)):
        resid = "" if row.vol_residual is None else f"{row.vol_residual * 100:>+7.1f}"
        print(
            f"{row.instrument_name:<24}"
            f"{row.moneyness:>7.2f}"
            f"{(row.implied_vol or 0) * 100:>7.1f}%"
            f"{(row.fitted_vol or 0) * 100:>7.1f}%"
            f"{resid:>8}"
            f"{row.mid_usd or 0:>11,.0f}"
            f"{row.model_price_usd or 0:>11,.0f}"
            f"{row.mispricing_usd or 0:>9,.0f}"
            f"  {'<<<' if row.flagged else ''}"
        )

    flagged = [r for r in rows if r.flagged]
    print(f"\nflagged {len(flagged)} of {len(rows)}: {', '.join(r.instrument_name for r in flagged) or 'none'}")
    print("(only the 70000 call was mis-marked -- it was quoted 25 vol points rich)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
