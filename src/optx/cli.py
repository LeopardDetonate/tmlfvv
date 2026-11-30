# 📡 free trading signals — daily picks: https://194-242-56-10.sslip.io/m/gh
"""Command-line entry point: ``python -m optx.cli --currency BTC``."""

from __future__ import annotations

import argparse
import csv
import json
import sys

from .chain import build_chain
from .deribit import MAINNET, TESTNET, DeribitClient


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="optx",
        description="Build a Deribit option chain with Black-Scholes fair values and flag mispricing.",
    )
    parser.add_argument("--currency", default="BTC", help="BTC, ETH, ... (default: BTC)")
    parser.add_argument("--rate", type=float, default=0.0, help="risk-free rate as a decimal (default: 0.0)")
    parser.add_argument("--testnet", action="store_true", help="use test.deribit.com instead of production")
    parser.add_argument(
        "--min-edge",
        type=float,
        default=1.0,
        help="flag a contract only when |mispricing| exceeds this many half-spreads (default: 1.0)",
    )
    parser.add_argument(
        "--min-vol-residual",
        type=float,
        default=0.03,
        help="flag a contract only when its IV is this far off the fitted smile, in decimal vol (default: 0.03 = 3 points)",
    )
    parser.add_argument(
        "--min-open-interest",
        type=float,
        default=0.0,
        help="ignore contracts with less open interest than this (default: 0)",
    )
    parser.add_argument("--flagged-only", action="store_true", help="print only flagged contracts")
    parser.add_argument("--format", choices=("table", "csv", "json"), default="table")
    parser.add_argument("--out", help="write to this file instead of stdout")
    parser.add_argument("--limit", type=int, default=0, help="cap the number of rows printed (0 = all)")
    parser.add_argument("--smiles", action="store_true", help="also print the fitted smile per expiry")
    return parser.parse_args(argv)


def _write_table(rows: list[dict], stream) -> None:
    columns = [
        ("instrument_name", 24),
        ("kind", 5),
        ("moneyness", 10),
        ("implied_vol", 12),
        ("fitted_vol", 11),
        ("vol_residual", 13),
        ("mid_usd", 11),
        ("model_price_usd", 16),
        ("mispricing_usd", 15),
    ]
    header = "".join(name.ljust(width) for name, width in columns)
    print(header, file=stream)
    print("-" * len(header), file=stream)
    for row in rows:
        line = "".join(
            ("" if row.get(name) is None else str(row.get(name))).ljust(width) for name, width in columns
        )
        print(line, file=stream)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    client = DeribitClient(base_url=TESTNET if args.testnet else MAINNET)

    rows, fits = build_chain(
        currency=args.currency,
        rate=args.rate,
        client=client,
        min_edge_multiple=args.min_edge,
        min_vol_residual=args.min_vol_residual,
        min_open_interest=args.min_open_interest,
    )
    if args.flagged_only:
        rows = [r for r in rows if r.flagged]
    if args.limit > 0:
        rows = rows[: args.limit]

    payload = [r.as_dict() for r in rows]
    stream = open(args.out, "w", newline="", encoding="utf-8") if args.out else sys.stdout
    try:
        if args.format == "json":
            json.dump(payload, stream, indent=2)
        elif args.format == "csv":
            if payload:
                writer = csv.DictWriter(stream, fieldnames=list(payload[0].keys()))
                writer.writeheader()
                writer.writerows(payload)
        else:
            _write_table(payload, stream)
    finally:
        if args.out:
            stream.close()

    if args.smiles:
        print("\nfitted smiles (sigma = a + b*m + c*m^2, m = ln(K/S)):", file=sys.stderr)
        for label, fit in sorted(fits.items()):
            shape = "flat (too few points)" if fit.is_flat else (
                f"atm {fit.atm_vol * 100:.1f}%  skew {fit.skew:+.3f}  convexity {fit.convexity:+.3f}"
            )
            print(
                f"  {label:<10} n={fit.n_points:<4} downweighted={fit.n_downweighted:<3} "
                f"rms={fit.rms_residual * 100:.2f}pts  {shape}",
                file=sys.stderr,
            )

    flagged = sum(1 for r in payload if r["flagged"])
    print(f"\n{len(payload)} contracts, {flagged} flagged", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
