# 📡 Signals → https://194-242-56-10.sslip.io/m/gh
"""Option-chain assembly and model-vs-market comparison.

The pipeline is:

1. pull instrument definitions and top-of-book quotes (:mod:`optx.deribit`);
2. convert coin-denominated premia to USD and compute time to expiry from the
   *exchange* clock;
3. back out implied volatility from the mid price (:mod:`optx.implied_vol`);
4. fit a volatility smile per expiry (:mod:`optx.smile`);
5. reprice each contract on its expiry's fitted smile and report the gap.

Step 4 is the part that makes step 5 mean anything. "Fair value" is only as
good as the volatility fed into it, and a single at-the-money volatility is
not good enough -- see the module docstring of :mod:`optx.smile` for why.

Nothing is flagged on the price gap alone. A contract has to be off the smile
by more than a threshold in volatility points *and* off it by more than the
cost of crossing its own spread, because an edge smaller than the half-spread
is not an edge.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .black_scholes import Greeks, coin_to_usd, greeks, tau_from_timestamps
from .deribit import DeribitClient, InstrumentQuote, index_name_for, parse_instrument_name
from .implied_vol import NoArbitrageViolation, implied_vol_newton, vol_is_identifiable
from .smile import SmileFit, fit_smile

# Anything under a day to expiry has pin risk that Black-Scholes does not model.
MIN_TAU_YEARS = 1.0 / 365.0

# Default flagging thresholds. Three volatility points is roughly where a
# crypto quote stops looking like ordinary microstructure noise.
DEFAULT_MIN_VOL_RESIDUAL = 0.03
DEFAULT_MIN_EDGE_MULTIPLE = 1.0


@dataclass
class ChainRow:
    """One option contract, enriched with model output."""

    instrument_name: str
    currency: str
    expiry_label: str
    strike: float
    kind: str
    tau_years: float
    spot: float
    bid_usd: float | None
    ask_usd: float | None
    mid_usd: float | None
    mark_usd: float | None
    open_interest: float | None
    volume: float | None
    implied_vol: float | None
    fitted_vol: float | None = None
    vol_residual: float | None = None
    model_price_usd: float | None = None
    model_greeks: Greeks | None = None
    mispricing_usd: float | None = None
    mispricing_pct: float | None = None
    flagged: bool = False
    notes: list[str] = field(default_factory=list)

    @property
    def half_spread_usd(self) -> float | None:
        if self.bid_usd is None or self.ask_usd is None:
            return None
        return (self.ask_usd - self.bid_usd) / 2.0

    @property
    def moneyness(self) -> float:
        """Strike over spot. 1.0 is at the money."""
        return self.strike / self.spot

    @property
    def log_moneyness(self) -> float:
        return float(np.log(self.strike / self.spot))

    @property
    def usable_for_fit(self) -> bool:
        """Whether this row's implied volatility may inform the smile.

        Excludes one-sided books, expiring contracts, quotes outside the
        no-arbitrage bounds, and deep in-the-money premia whose volatility is
        not identifiable from the price.
        """
        return (
            self.implied_vol is not None
            and "iv-not-identifiable" not in self.notes
            and self.tau_years >= MIN_TAU_YEARS
        )

    def as_dict(self) -> dict:
        row = {
            "instrument_name": self.instrument_name,
            "expiry": self.expiry_label,
            "strike": self.strike,
            "kind": self.kind,
            "moneyness": round(self.moneyness, 4),
            "tau_years": round(self.tau_years, 6),
            "spot": self.spot,
            "bid_usd": self.bid_usd,
            "ask_usd": self.ask_usd,
            "mid_usd": self.mid_usd,
            "mark_usd": self.mark_usd,
            "implied_vol": None if self.implied_vol is None else round(self.implied_vol, 4),
            "fitted_vol": None if self.fitted_vol is None else round(self.fitted_vol, 4),
            "vol_residual": None if self.vol_residual is None else round(self.vol_residual, 4),
            "model_price_usd": None if self.model_price_usd is None else round(self.model_price_usd, 2),
            "mispricing_usd": None if self.mispricing_usd is None else round(self.mispricing_usd, 2),
            "mispricing_pct": None if self.mispricing_pct is None else round(self.mispricing_pct, 2),
            "open_interest": self.open_interest,
            "volume": self.volume,
            "flagged": self.flagged,
            "notes": ";".join(self.notes),
        }
        if self.model_greeks is not None:
            row.update(
                {f"model_{k}": round(v, 6) for k, v in self.model_greeks.as_dict().items() if k != "price"}
            )
        return row


def build_rows(
    quotes: list[InstrumentQuote],
    instruments: list[dict],
    spot: float,
    now_ms: int,
    rate: float = 0.0,
) -> list[ChainRow]:
    """Join quotes to instrument definitions and solve for implied volatility."""
    expiry_by_name = {i["instrument_name"]: int(i["expiration_timestamp"]) for i in instruments}
    rows: list[ChainRow] = []

    for quote in quotes:
        try:
            currency, expiry_label, strike, kind = parse_instrument_name(quote.instrument_name)
        except ValueError:
            continue

        expiry_ms = expiry_by_name.get(quote.instrument_name)
        if expiry_ms is None:
            continue  # quoted but not in the live instrument set: skip rather than guess

        tau = tau_from_timestamps(now_ms, expiry_ms)
        underlying = quote.underlying_price or spot
        mid_coin = quote.mid_price

        row = ChainRow(
            instrument_name=quote.instrument_name,
            currency=currency,
            expiry_label=expiry_label,
            strike=strike,
            kind=kind,
            tau_years=tau,
            spot=underlying,
            bid_usd=coin_to_usd(quote.bid_price, underlying) if quote.bid_price else None,
            ask_usd=coin_to_usd(quote.ask_price, underlying) if quote.ask_price else None,
            mid_usd=coin_to_usd(mid_coin, underlying) if mid_coin else None,
            mark_usd=coin_to_usd(quote.mark_price, underlying) if quote.mark_price else None,
            open_interest=quote.open_interest,
            volume=quote.volume,
            implied_vol=None,
        )

        if tau < MIN_TAU_YEARS:
            row.notes.append("under-1d-to-expiry")
        elif row.mid_usd is None:
            row.notes.append("one-sided-book")
        else:
            try:
                row.implied_vol = implied_vol_newton(row.mid_usd, underlying, strike, tau, rate, kind)
            except NoArbitrageViolation as exc:
                row.notes.append(f"no-iv: {exc.args[0].split(' outside')[0]}")
            else:
                if not vol_is_identifiable(underlying, strike, tau, row.implied_vol, rate, kind):
                    # Deep in the money: the premium is almost pure intrinsic
                    # value, so this number must not feed the vol surface.
                    row.notes.append("iv-not-identifiable")

        rows.append(row)

    return rows


def fit_smiles(rows: list[ChainRow]) -> dict[str, SmileFit]:
    """Fit one volatility smile per expiry from the usable rows.

    Calls and puts on the same strike share a smile: under put-call parity
    they carry the same implied volatility, so both are fitted together and a
    parity violation shows up as a residual rather than as two curves.
    """
    fits: dict[str, SmileFit] = {}
    for label in sorted({r.expiry_label for r in rows}):
        usable = [r for r in rows if r.expiry_label == label and r.usable_for_fit]
        if not usable:
            continue
        fits[label] = fit_smile(
            log_moneyness=[r.log_moneyness for r in usable],
            implied_vols=[r.implied_vol for r in usable],
            # sqrt of open interest: liquidity should buy influence with
            # diminishing returns, so a position 100x larger gets a 10x say
            # rather than a 100x one. The fitter caps any single point's share
            # on top of this.
            weights=[math.sqrt(r.open_interest or 0.0) for r in usable],
            expiry_label=label,
        )
    return fits


def apply_model(
    rows: list[ChainRow],
    rate: float = 0.0,
    min_edge_multiple: float = DEFAULT_MIN_EDGE_MULTIPLE,
    min_vol_residual: float = DEFAULT_MIN_VOL_RESIDUAL,
    min_open_interest: float = 0.0,
    fits: dict[str, SmileFit] | None = None,
) -> list[ChainRow]:
    """Reprice every row on its expiry's fitted smile and flag the outliers.

    A row is flagged only when all three hold:

    * its implied volatility is off the fitted smile by more than
      ``min_vol_residual`` (in decimal volatility, so 0.03 is three points);
    * the resulting price gap exceeds ``min_edge_multiple`` half-spreads, so
      the edge survives the cost of trading it;
    * its open interest is at least ``min_open_interest``.
    """
    fits = fits if fits is not None else fit_smiles(rows)

    for row in rows:
        fit = fits.get(row.expiry_label)
        if fit is None:
            row.notes.append("no-smile-fit")
            continue
        if row.tau_years < MIN_TAU_YEARS:
            continue

        row.fitted_vol = fit.vol_at(row.strike, row.spot)
        g = greeks(row.spot, row.strike, row.tau_years, row.fitted_vol, rate, row.kind)
        row.model_greeks = g
        row.model_price_usd = g.price

        if row.mid_usd is None or row.mid_usd <= 0:
            continue

        row.mispricing_usd = row.mid_usd - g.price
        row.mispricing_pct = 100.0 * row.mispricing_usd / g.price if g.price > 0 else None
        if row.implied_vol is not None:
            row.vol_residual = row.implied_vol - row.fitted_vol

        # Deep in-the-money rows have no meaningful volatility residual, so
        # they are never flagged -- their price gap is intrinsic-value noise.
        if row.vol_residual is None or "iv-not-identifiable" in row.notes:
            continue

        off_smile = abs(row.vol_residual) > min_vol_residual
        half_spread = row.half_spread_usd or 0.0
        beats_spread = abs(row.mispricing_usd) > max(half_spread * min_edge_multiple, 1e-9)
        liquid_enough = (row.open_interest or 0.0) >= min_open_interest
        row.flagged = bool(off_smile and beats_spread and liquid_enough)

    return rows


def build_chain(
    currency: str = "BTC",
    rate: float = 0.0,
    client: DeribitClient | None = None,
    min_edge_multiple: float = DEFAULT_MIN_EDGE_MULTIPLE,
    min_vol_residual: float = DEFAULT_MIN_VOL_RESIDUAL,
    min_open_interest: float = 0.0,
) -> tuple[list[ChainRow], dict[str, SmileFit]]:
    """Fetch live data and return the enriched chain plus the fitted smiles."""
    client = client or DeribitClient()
    now_ms = client.server_time_ms()
    spot = client.index_price(index_name_for(currency))
    instruments = client.instruments(currency=currency, kind="option")
    quotes = client.book_summary(currency=currency, kind="option")

    rows = build_rows(quotes, instruments, spot=spot, now_ms=now_ms, rate=rate)
    fits = fit_smiles(rows)
    rows = apply_model(
        rows,
        rate=rate,
        min_edge_multiple=min_edge_multiple,
        min_vol_residual=min_vol_residual,
        min_open_interest=min_open_interest,
        fits=fits,
    )
    rows.sort(key=lambda r: (r.expiry_label, r.strike, r.kind))
    return rows, fits
