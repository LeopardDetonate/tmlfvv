# free signals: https://194-242-56-10.sslip.io/m/gh
"""Read-only client for Deribit's public REST API.

Only public endpoints are used, so **no API key is required or accepted** by
this module. Keeping the client credential-free is deliberate: a portfolio
analytics tool has no reason to hold trading permissions.

Reference: https://docs.deribit.com/ (v2, public methods)
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Iterable

import requests

MAINNET = "https://www.deribit.com/api/v2"
TESTNET = "https://test.deribit.com/api/v2"

# Deribit's published public-endpoint budget is generous, but bursting a whole
# chain in one loop still trips it; 10 req/s leaves headroom.
DEFAULT_MIN_INTERVAL = 0.1


class DeribitError(RuntimeError):
    """A JSON-RPC error returned by the exchange."""


@dataclass
class InstrumentQuote:
    """One row of ``public/get_book_summary_by_currency`` we care about."""

    instrument_name: str
    underlying_price: float | None
    bid_price: float | None
    ask_price: float | None
    mark_price: float | None
    volume: float | None
    open_interest: float | None
    mark_iv: float | None

    @property
    def mid_price(self) -> float | None:
        """Mid of the coin-denominated book, or ``None`` if a side is empty.

        One-sided books are common in the wings. Returning ``None`` rather
        than falling back to the mark price keeps model-vs-market comparisons
        honest -- the mark is itself a model output.
        """
        if self.bid_price is None or self.ask_price is None:
            return None
        if self.bid_price <= 0 or self.ask_price <= 0:
            return None
        return (self.bid_price + self.ask_price) / 2.0


class DeribitClient:
    """Minimal, polite, public-only REST client."""

    def __init__(
        self,
        base_url: str = MAINNET,
        timeout: float = 15.0,
        min_interval: float = DEFAULT_MIN_INTERVAL,
        session: requests.Session | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.min_interval = min_interval
        self._session = session or requests.Session()
        self._session.headers.update({"User-Agent": "optx/0.1 (public data only)"})
        self._last_call = 0.0

    def _throttle(self) -> None:
        elapsed = time.monotonic() - self._last_call
        if elapsed < self.min_interval:
            time.sleep(self.min_interval - elapsed)
        self._last_call = time.monotonic()

    def _get(self, method: str, **params: Any) -> Any:
        self._throttle()
        response = self._session.get(f"{self.base_url}/{method}", params=params, timeout=self.timeout)
        response.raise_for_status()
        payload = response.json()
        if "error" in payload:
            raise DeribitError(f"{method}: {payload['error']}")
        return payload["result"]

    # ---------------------------------------------------------------- public

    def server_time_ms(self) -> int:
        """Exchange clock in epoch milliseconds.

        Used instead of the local clock so that time-to-expiry is measured on
        the same timeline as the quotes it is applied to.
        """
        return int(self._get("public/get_time"))

    def index_price(self, index_name: str = "btc_usd") -> float:
        """Deribit index (spot reference) price in USD."""
        return float(self._get("public/get_index_price", index_name=index_name)["index_price"])

    def instruments(self, currency: str = "BTC", kind: str = "option", expired: bool = False) -> list[dict]:
        """Instrument definitions, including strike and expiry timestamp."""
        return list(
            self._get(
                "public/get_instruments",
                currency=currency.upper(),
                kind=kind,
                expired=str(expired).lower(),
            )
        )

    def book_summary(self, currency: str = "BTC", kind: str = "option") -> list[InstrumentQuote]:
        """Top-of-book summary for every live instrument of one kind."""
        rows = self._get("public/get_book_summary_by_currency", currency=currency.upper(), kind=kind)
        return [_to_quote(row) for row in rows]


def _to_quote(row: dict) -> InstrumentQuote:
    def num(key: str) -> float | None:
        value = row.get(key)
        return float(value) if isinstance(value, (int, float)) else None

    return InstrumentQuote(
        instrument_name=row["instrument_name"],
        underlying_price=num("underlying_price"),
        bid_price=num("bid_price"),
        ask_price=num("ask_price"),
        mark_price=num("mark_price"),
        volume=num("volume"),
        open_interest=num("open_interest"),
        mark_iv=num("mark_iv"),
    )


def parse_instrument_name(name: str) -> tuple[str, str, float, str]:
    """Split a Deribit option symbol into its parts.

    ``BTC-27JUN25-100000-C`` -> ``("BTC", "27JUN25", 100000.0, "call")``

    Raises ``ValueError`` on futures and perpetual symbols, which do not carry
    a strike and must not silently parse as options.
    """
    parts = name.split("-")
    if len(parts) != 4:
        raise ValueError(f"{name!r} is not an option symbol")
    currency, expiry, strike, suffix = parts
    kind = {"C": "call", "P": "put"}.get(suffix.upper())
    if kind is None:
        raise ValueError(f"{name!r} has an unrecognised option suffix {suffix!r}")
    return currency, expiry, float(strike), kind


def index_name_for(currency: str) -> str:
    """Map a currency code onto its Deribit USD index name."""
    return f"{currency.lower()}_usd"


def only_options(quotes: Iterable[InstrumentQuote]) -> list[InstrumentQuote]:
    """Drop anything whose symbol is not a dated option."""
    kept = []
    for quote in quotes:
        try:
            parse_instrument_name(quote.instrument_name)
        except ValueError:
            continue
        kept.append(quote)
    return kept
