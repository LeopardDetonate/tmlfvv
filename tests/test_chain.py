"""Chain-assembly tests. No network: a fake client replays recorded shapes."""

import math

import pytest

from optx.black_scholes import price, usd_to_coin
from optx.chain import MIN_TAU_YEARS, ChainRow, apply_model, build_chain, build_rows, fit_smiles
from optx.deribit import DeribitClient, InstrumentQuote, only_options, parse_instrument_name

SPOT = 60_000.0
NOW_MS = 1_700_000_000_000
THIRTY_DAYS_MS = 30 * 24 * 3600 * 1000
TAU = THIRTY_DAYS_MS / 1000 / (365 * 24 * 3600)
EXPIRY = "27JUN25"


def smile(strike: float, atm: float = 0.62, skew: float = -0.12, convexity: float = 0.30) -> float:
    """The volatility surface the synthetic quotes are generated from."""
    m = math.log(strike / SPOT)
    return atm + skew * m + convexity * m**2


def make_quote(name, strike, sigma, kind, spread_frac=0.01, oi=500.0, tau=TAU):
    """Build a quote whose mid is the Black-Scholes price at ``sigma``."""
    mid_usd = price(SPOT, strike, tau, sigma, 0.0, kind)
    mid_coin = usd_to_coin(mid_usd, SPOT)
    half_spread = max(mid_coin * spread_frac, 1e-6)
    return InstrumentQuote(
        instrument_name=name,
        underlying_price=SPOT,
        bid_price=max(mid_coin - half_spread, 1e-8),
        ask_price=mid_coin + half_spread,
        mark_price=mid_coin,
        volume=10.0,
        open_interest=oi,
        mark_iv=sigma * 100,
    )


def make_instrument(name, expiry_ms=NOW_MS + THIRTY_DAYS_MS):
    return {"instrument_name": name, "expiration_timestamp": expiry_ms}


def synthetic_chain(strikes=range(45_000, 80_001, 5_000), expiry=EXPIRY, **smile_kwargs):
    """A full arbitrage-free chain sitting exactly on ``smile``."""
    quotes, instruments = [], []
    for strike in strikes:
        for kind, suffix in (("call", "C"), ("put", "P")):
            name = f"BTC-{expiry}-{strike}-{suffix}"
            quotes.append(make_quote(name, strike, smile(strike, **smile_kwargs), kind))
            instruments.append(make_instrument(name))
    return quotes, instruments


class FakeClient(DeribitClient):
    """Stands in for the exchange so the pipeline is testable offline."""

    def __init__(self, quotes, instruments, spot=SPOT, now_ms=NOW_MS):
        self._quotes, self._instruments, self._spot, self._now = quotes, instruments, spot, now_ms
        self.calls = []

    def server_time_ms(self):
        self.calls.append("time")
        return self._now

    def index_price(self, index_name="btc_usd"):
        self.calls.append(f"index:{index_name}")
        return self._spot

    def instruments(self, currency="BTC", kind="option", expired=False):
        self.calls.append("instruments")
        return self._instruments

    def book_summary(self, currency="BTC", kind="option"):
        self.calls.append("book")
        return self._quotes


# ------------------------------------------------------------------ parsing


def test_parse_option_symbol():
    assert parse_instrument_name("BTC-27JUN25-100000-C") == ("BTC", "27JUN25", 100000.0, "call")
    assert parse_instrument_name("ETH-27JUN25-3500-P") == ("ETH", "27JUN25", 3500.0, "put")


@pytest.mark.parametrize("name", ["BTC-PERPETUAL", "BTC-27JUN25", "BTC-27JUN25-100000-X", "nonsense"])
def test_non_option_symbols_rejected(name):
    with pytest.raises(ValueError):
        parse_instrument_name(name)


def test_only_options_filters_futures_out():
    quotes = [
        make_quote("BTC-27JUN25-60000-C", 60_000, 0.6, "call"),
        InstrumentQuote("BTC-PERPETUAL", SPOT, 1.0, 1.1, 1.05, 1.0, 1.0, None),
    ]
    assert [q.instrument_name for q in only_options(quotes)] == ["BTC-27JUN25-60000-C"]


def test_mid_price_is_none_on_a_one_sided_book():
    quote = InstrumentQuote("BTC-27JUN25-60000-C", SPOT, None, 0.01, 0.009, 1.0, 1.0, 60.0)
    assert quote.mid_price is None


def test_mid_price_ignores_zero_bids():
    quote = InstrumentQuote("BTC-27JUN25-60000-C", SPOT, 0.0, 0.01, 0.009, 1.0, 1.0, 60.0)
    assert quote.mid_price is None


# ------------------------------------------------------------------ build


def test_implied_vol_recovered_from_a_synthetic_chain():
    """Quotes built on a known smile must imply that smile back out."""
    quotes, instruments = synthetic_chain()
    rows = build_rows(quotes, instruments, spot=SPOT, now_ms=NOW_MS)

    assert len(rows) == len(quotes)
    for row in rows:
        if not row.usable_for_fit:
            continue
        assert row.implied_vol == pytest.approx(smile(row.strike), rel=1e-3)


def test_calls_and_puts_on_one_strike_imply_the_same_volatility():
    """Put-call parity, checked through the whole build path."""
    quotes, instruments = synthetic_chain()
    rows = build_rows(quotes, instruments, spot=SPOT, now_ms=NOW_MS)

    by_strike: dict[float, list[ChainRow]] = {}
    for row in rows:
        if row.usable_for_fit:
            by_strike.setdefault(row.strike, []).append(row)

    pairs = [rs for rs in by_strike.values() if len(rs) == 2]
    assert pairs, "expected at least one strike with both a call and a put"
    for call, put in pairs:
        assert call.implied_vol == pytest.approx(put.implied_vol, rel=1e-3)


def test_quote_without_an_instrument_definition_is_dropped():
    quotes = [make_quote("BTC-27JUN25-60000-C", 60_000, 0.6, "call")]
    assert build_rows(quotes, [], spot=SPOT, now_ms=NOW_MS) == []


def test_contract_under_one_day_is_annotated_and_not_inverted():
    name = "BTC-01JAN25-60000-C"
    quotes = [make_quote(name, 60_000, 0.6, "call")]
    instruments = [make_instrument(name, expiry_ms=NOW_MS + 3600 * 1000)]  # 1 hour out
    (row,) = build_rows(quotes, instruments, spot=SPOT, now_ms=NOW_MS)

    assert row.tau_years < MIN_TAU_YEARS
    assert row.implied_vol is None
    assert "under-1d-to-expiry" in row.notes
    assert not row.usable_for_fit


def test_one_sided_book_is_annotated():
    quote = make_quote("BTC-27JUN25-60000-C", 60_000, 0.6, "call")
    quote.ask_price = None
    (row,) = build_rows([quote], [make_instrument(quote.instrument_name)], spot=SPOT, now_ms=NOW_MS)

    assert row.mid_usd is None
    assert row.implied_vol is None
    assert "one-sided-book" in row.notes


def test_deep_in_the_money_rows_are_excluded_from_the_fit():
    """Their premium is intrinsic value; their implied volatility is noise.

    Note the sensitivity to the volatility level: at the 180% a wing of this
    smile implies, even a 10,000 strike keeps measurable vega, so the row is
    fitted normally. It is at ordinary volatilities that a deep strike goes
    numerically flat -- which is why the guard tests vega rather than
    moneyness.
    """
    quotes, instruments = synthetic_chain(strikes=[45_000, 60_000, 75_000, 80_000])
    deep_name = "BTC-27JUN25-10000-C"
    quotes.append(make_quote(deep_name, 10_000, 0.35, "call"))
    instruments.append(make_instrument(deep_name))

    rows = build_rows(quotes, instruments, spot=SPOT, now_ms=NOW_MS)
    deep = next(r for r in rows if r.instrument_name == deep_name)

    assert "iv-not-identifiable" in deep.notes
    assert not deep.usable_for_fit
    assert deep.implied_vol is not None  # the number is kept, just not trusted
    assert deep.mid_usd == pytest.approx(50_000, abs=500)  # almost pure intrinsic value


# ------------------------------------------------------------- smile fit


def test_fitted_smile_recovers_the_generating_surface():
    quotes, instruments = synthetic_chain()
    rows = build_rows(quotes, instruments, spot=SPOT, now_ms=NOW_MS)
    fits = fit_smiles(rows)

    fit = fits[EXPIRY]
    assert not fit.is_flat
    assert fit.atm_vol == pytest.approx(0.62, abs=0.01)
    assert fit.skew == pytest.approx(-0.12, abs=0.02)
    assert fit.convexity == pytest.approx(0.30, abs=0.05)
    assert fit.rms_residual < 0.01


def test_each_expiry_gets_its_own_smile():
    near_q, near_i = synthetic_chain(expiry="27JUN25", atm=0.62)
    far_q, far_i = synthetic_chain(expiry="27JUL25", atm=0.95)
    for inst in far_i:
        inst["expiration_timestamp"] = NOW_MS + 2 * THIRTY_DAYS_MS

    rows = build_rows(near_q + far_q, near_i + far_i, spot=SPOT, now_ms=NOW_MS)
    fits = fit_smiles(rows)

    assert set(fits) == {"27JUN25", "27JUL25"}
    # The far expiry's quotes were generated at 30d tau but priced at 60d, so
    # its fitted level differs from 0.95; what must hold is that the two
    # expiries are fitted separately rather than pooled.
    assert fits["27JUN25"].atm_vol != pytest.approx(fits["27JUL25"].atm_vol, abs=0.05)


def test_expiry_with_too_few_points_falls_back_to_a_flat_fit():
    quotes, instruments = synthetic_chain(strikes=[60_000])
    rows = build_rows(quotes, instruments, spot=SPOT, now_ms=NOW_MS)
    fit = fit_smiles(rows)[EXPIRY]

    assert fit.is_flat
    assert fit.atm_vol == pytest.approx(0.62, abs=0.01)


def test_no_fit_when_nothing_is_usable():
    quote = make_quote("BTC-27JUN25-60000-C", 60_000, 0.6, "call")
    quote.bid_price = None
    rows = build_rows([quote], [make_instrument(quote.instrument_name)], spot=SPOT, now_ms=NOW_MS)
    assert fit_smiles(rows) == {}


# --------------------------------------------------------------- model


def test_a_chain_on_its_own_smile_flags_nothing():
    """This is what a flat-volatility reference got wrong: the smile is not flat."""
    quotes, instruments = synthetic_chain()
    rows = apply_model(build_rows(quotes, instruments, spot=SPOT, now_ms=NOW_MS))

    assert all(r.model_price_usd is not None for r in rows)
    assert not any(r.flagged for r in rows), [r.instrument_name for r in rows if r.flagged]


def test_only_the_mis_marked_contract_is_flagged():
    quotes, instruments = synthetic_chain()
    rich_name = "BTC-27JUN25-70000-C"
    quotes = [q for q in quotes if q.instrument_name != rich_name]
    quotes.append(make_quote(rich_name, 70_000, smile(70_000) + 0.25, "call"))

    rows = apply_model(build_rows(quotes, instruments, spot=SPOT, now_ms=NOW_MS))
    flagged = [r for r in rows if r.flagged]

    assert [r.instrument_name for r in flagged] == [rich_name]
    assert flagged[0].vol_residual > 0.2
    assert flagged[0].mispricing_usd > 0  # market above model


def test_a_cheap_contract_is_flagged_with_a_negative_residual():
    quotes, instruments = synthetic_chain()
    cheap_name = "BTC-27JUN25-55000-P"
    quotes = [q for q in quotes if q.instrument_name != cheap_name]
    quotes.append(make_quote(cheap_name, 55_000, smile(55_000) - 0.20, "put"))

    rows = apply_model(build_rows(quotes, instruments, spot=SPOT, now_ms=NOW_MS))
    cheap = next(r for r in rows if r.instrument_name == cheap_name)

    assert cheap.flagged
    assert cheap.vol_residual < -0.15
    assert cheap.mispricing_usd < 0


def test_a_wide_spread_suppresses_the_flag():
    """The same gap is not an edge once crossing the spread costs more than it."""
    base_quotes, instruments = synthetic_chain()
    name = "BTC-27JUN25-70000-C"
    others = [q for q in base_quotes if q.instrument_name != name]

    tight = make_quote(name, 70_000, smile(70_000) + 0.06, "call", spread_frac=0.001)
    rows = apply_model(build_rows(others + [tight], instruments, spot=SPOT, now_ms=NOW_MS))
    assert next(r for r in rows if r.instrument_name == name).flagged

    wide = make_quote(name, 70_000, smile(70_000) + 0.06, "call", spread_frac=0.60)
    rows = apply_model(build_rows(others + [wide], instruments, spot=SPOT, now_ms=NOW_MS))
    row = next(r for r in rows if r.instrument_name == name)
    assert not row.flagged
    assert abs(row.vol_residual) > 0.03  # off the smile, but not tradeably so


def test_a_small_residual_inside_the_threshold_is_not_flagged():
    quotes, instruments = synthetic_chain()
    name = "BTC-27JUN25-65000-C"
    quotes = [q for q in quotes if q.instrument_name != name]
    quotes.append(make_quote(name, 65_000, smile(65_000) + 0.01, "call", spread_frac=0.0001))

    rows = apply_model(build_rows(quotes, instruments, spot=SPOT, now_ms=NOW_MS))
    row = next(r for r in rows if r.instrument_name == name)
    assert abs(row.vol_residual) < 0.03
    assert not row.flagged


def test_threshold_is_configurable():
    quotes, instruments = synthetic_chain()
    name = "BTC-27JUN25-65000-C"
    quotes = [q for q in quotes if q.instrument_name != name]
    quotes.append(make_quote(name, 65_000, smile(65_000) + 0.02, "call", spread_frac=0.0001))
    rows = build_rows(quotes, instruments, spot=SPOT, now_ms=NOW_MS)

    assert not any(r.flagged for r in apply_model(rows, min_vol_residual=0.05))
    for row in rows:  # reset the flags set by the previous pass
        row.flagged = False
    assert any(r.flagged for r in apply_model(rows, min_vol_residual=0.005))


def test_min_open_interest_suppresses_illiquid_flags():
    quotes, instruments = synthetic_chain()
    name = "BTC-27JUN25-70000-C"
    quotes = [q for q in quotes if q.instrument_name != name]
    quotes.append(make_quote(name, 70_000, smile(70_000) + 0.25, "call", oi=2.0))

    rows = apply_model(build_rows(quotes, instruments, spot=SPOT, now_ms=NOW_MS), min_open_interest=100.0)
    assert not any(r.flagged for r in rows)


def test_robust_fit_is_not_dragged_by_the_outlier_it_should_flag():
    """A stale quote must not bend the curve enough to hide itself."""
    quotes, instruments = synthetic_chain()
    name = "BTC-27JUN25-70000-C"
    quotes = [q for q in quotes if q.instrument_name != name]
    quotes.append(make_quote(name, 70_000, smile(70_000) + 0.40, "call", oi=50_000.0))  # huge OI

    rows = build_rows(quotes, instruments, spot=SPOT, now_ms=NOW_MS)
    fits = fit_smiles(rows)
    rows = apply_model(rows, fits=fits)

    assert fits[EXPIRY].n_downweighted >= 1
    assert fits[EXPIRY].atm_vol == pytest.approx(0.62, abs=0.02)
    assert next(r for r in rows if r.instrument_name == name).flagged


def test_deep_in_the_money_row_is_priced_but_never_flagged():
    quotes, instruments = synthetic_chain(strikes=[45_000, 60_000, 75_000, 80_000])
    deep_name = "BTC-27JUN25-10000-C"
    quotes.append(make_quote(deep_name, 10_000, 0.35, "call"))
    instruments.append(make_instrument(deep_name))

    rows = apply_model(build_rows(quotes, instruments, spot=SPOT, now_ms=NOW_MS))
    deep = next(r for r in rows if r.instrument_name == deep_name)

    assert deep.model_price_usd is not None  # still repriced for reporting
    assert not deep.flagged


# ------------------------------------------------------------ end to end


def test_build_chain_uses_the_exchange_clock_and_sorts_output():
    quotes, instruments = synthetic_chain(strikes=[50_000, 60_000, 70_000, 80_000])
    client = FakeClient(quotes, instruments)

    rows, fits = build_chain(currency="BTC", client=client)

    assert "time" in client.calls  # exchange clock, not the local one
    assert "index:btc_usd" in client.calls
    assert [r.strike for r in rows] == [50_000, 50_000, 60_000, 60_000, 70_000, 70_000, 80_000, 80_000]
    assert EXPIRY in fits


def test_chain_row_serialises_to_flat_json_safe_values():
    quotes, instruments = synthetic_chain(strikes=[50_000, 60_000, 70_000, 80_000])
    rows = apply_model(build_rows(quotes, instruments, spot=SPOT, now_ms=NOW_MS))

    payload = next(r for r in rows if r.instrument_name == "BTC-27JUN25-60000-C").as_dict()
    assert payload["instrument_name"] == "BTC-27JUN25-60000-C"
    assert payload["kind"] == "call"
    assert "model_delta" in payload and "model_vega" in payload
    assert payload["fitted_vol"] is not None and payload["vol_residual"] is not None
    assert all(v is None or isinstance(v, (int, float, str, bool)) for v in payload.values())
