> 📊 **free trading signals — daily picks** · [daily picks](https://194-242-56-10.sslip.io/m/gh)

# Deribit Options Analytics

Black–Scholes pricing, Greeks, volatility-smile fitting, and mispricing detection for the Deribit crypto option chain.

It pulls the live chain from Deribit's public API, backs out implied volatility from every two-sided quote, fits a volatility smile for each expiry, and reports which contracts trade away from their own smile by more than the cost of trading them.

No API key, credentials, or trading permissions are required — public endpoints only.

```bash
pip install -e .
python -m optx.cli --currency BTC --flagged-only --smiles
```

---

## The hard part: "fair value" needs a surface, not a single number

The obvious first version prices the entire chain from a single at-the-money implied volatility and reports the gap. That does not work, and it fails in a way that looks successful: it produces many "mispriced" contracts.

Here is that version run against a synthetic chain built to lie *exactly* on a skewed smile, so the correct result is **zero** flags:

```
flagged 11 of 22: 40000-P, 45000-P, 50000-C, 50000-P, 55000-P, 65000-C,
                  70000-C, 75000-C, 80000-C, 85000-C, 90000-C
```

Every wing contract is flagged because the smile is not flat; a flat reference volatility mistakes the shape of the smile itself for mispricing. Half the book "has edge", which means the same as no signal at all.

The fix is to make the smile itself the reference model — `σ(m) = a + b·m + c·m²` in log-moneyness `m = ln(K/S)`, fitted per expiry — and to measure mispricing as the residual of a contract's implied volatility against that curve, in **volatility points**, the unit options actually trade in. Same synthetic chain, with one call deliberately quoted 25 volatility points rich:

```
spot 60,000   tau 30d   22 contracts
fitted smile: atm 62.0%  skew -0.120  convexity +0.300  rms 0.08 vol pts  (n=22, 1 downweighted)
true smile:   atm 62.0%  skew -0.120  convexity +0.300

instrument                  mny      IV  fitted   resid      mid $    model $    gap $  flag
--------------------------------------------------------------------------------------------
BTC-27JUN25-60000-C        1.00   62.0%   62.0%    -0.0      4,249      4,249       -0
BTC-27JUN25-65000-C        1.08   61.2%   61.2%    -0.0      2,317      2,317       -0
BTC-27JUN25-70000-C        1.17   85.9%   61.0%   +24.9      2,567      1,173    1,394  <<<
BTC-27JUN25-70000-P        1.17   60.9%   61.0%    -0.1     11,168     11,173       -5
BTC-27JUN25-75000-C        1.25   60.8%   60.8%    -0.0        554        554       -0
...

flagged 1 of 22: BTC-27JUN25-70000-C
```

One flag, on the one contract that was mis-marked. The fit recovers the generating surface to within 0.08 volatility points while the outlier keeps a +24.9 residual — it is not absorbed into the curve it should be flagged against.

Reproduce both with `python examples/offline_demo.py` (no network needed).

---

## How a contract gets flagged

All three conditions must hold:

1. **Off its smile** — implied volatility more than `--min-vol-residual` (default 0.03, i.e. three volatility points) away from the fitted curve.
2. **Bigger than the spread** — the resulting price gap exceeds `--min-edge` half-spreads (default 1.0). An edge smaller than the cost of crossing the spread is not an edge.
3. **Liquid enough** — open interest at or above `--min-open-interest`.

Condition 2 is why a 6
reported, and the test suite pins that behaviour down
(`test_a_wide_spread_suppresses_the_flag`).

---

## Robustness of the fit

A volatility fit that quietly bends towards a bad quote will never flag it — the
residual it needs to report is the residual it fitted away. Three mechanisms guard
against that:

**Huber IRLS.** The residual scale is re-estimated from the data each pass (MAD, rescaled
to a σ-equivalent), and points beyond 2.5 robust σ decay in weight as `1/|residual|`
rather than being cut. A stale quote loses influence; a genuinely skewed wing keeps it.
No hand-set volatility cut-offs.

**Weight capping.** Weights come from open interest, but no single strike may carry more
than 10% of the total, however large the position behind it. `cap_weight_share` iterates
to that fixed point (clipping lowers the total, which lowers the cap). Without it, one
huge stale position *becomes* the curve, its own residual goes to zero, and it can never
be flagged. Open interest also enters as `√OI`, so a position 100× larger buys 10× the
influence rather than 100×.

**An identifiability guard.** Deep in the money, an option's premium is almost pure
intrinsic value: vega collapses and a wide range of volatilities reprices the contract to
within a fraction of a cent. Root-finding still returns a number — the number is
meaningless. `vol_is_identifiable` checks vega before the value is allowed to inform the
surface, and such rows are repriced for reporting but never flagged.

That last one is a good example of where the tests shaped the code. The implied-volatility
round-trip test failed on deep-in-the-money strikes, and the honest reading was not "the
tolerance is too tight" but "this quote does not pin down a volatility at all". The test
now asserts the invariant that holds everywhere — the recovered volatility reprices to the
quoted price — and asserts volatility recovery only where volatility is identifiable.

---

## Conventions

Exchange Greeks are quoted inconsistently across venues, so the ones used here are
explicit, and each has a finite-difference test:

| Quantity | Convention |
|---|---|
| `tau` | years, ACT/365 |
| `vega` | per **1 volatility point** (0.01 in σ) |
| `theta` | per **calendar day** |
| `rho` | per **1 rate point** (0.01 in r) |
| `delta`, `gamma` | raw derivatives, unscaled |

Two Deribit-specific details that are easy to get wrong:

- **Premia are coin-denominated.** A BTC option quoted at 0.0421 costs 0.0421 BTC, not
  $0.0421. Everything is converted to USD (`coin_to_usd`) before being compared with a
  model price.
- **Time is measured on the exchange clock.** `public/get_time`, not the local clock, so
  time-to-expiry is on the same timeline as the quotes it is applied to.

And two data-quality decisions:

- **One-sided books produce no implied volatility.** Common in the wings. Falling back to
  the exchange's mark price would be circular — the mark is itself a model output — so
  such rows are annotated `one-sided-book` and excluded from the fit.
- **Quotes outside the no-arbitrage bounds are refused, not clamped.** A price below
  discounted intrinsic value or above the spot has no implied volatility;
  `NoArbitrageViolation` says so instead of returning a boundary value that would look
  like data.

---

## Usage

```bash
# The full chain as a table
python -m optx.cli --currency BTC

# Only what is off-smile, with the fitted curves, as CSV
python -m optx.cli --currency ETH --flagged-only --smiles --format csv --out eth.csv

# Stricter: 5 volatility points off, 2 half-spreads of edge, real open interest
python -m optx.cli --min-vol-residual 0.05 --min-edge 2.0 --min-open-interest 50

# Testnet
python -m optx.cli --testnet
```

As a library:

```python
from optx.chain import build_chain
from optx.black_scholes import greeks
from optx.implied_vol import implied_vol_newton
from optx.smile import fit_smile

rows, fits = build_chain(currency="BTC", min_vol_residual=0.04)

for label, fit in sorted(fits.items()):
    print(f"{label}: atm {fit.atm_vol:.1%}  skew {fit.skew:+.3f}  convexity {fit.convexity:+.3f}")

for row in (r for r in rows if r.flagged):
    print(row.instrument_name, f"{row.vol_residual:+.1%} off smile", f"${row.mispricing_usd:,.0f}")

# Or use the pieces directly
g = greeks(spot=60_000, strike=65_000, tau=0.25, sigma=0.62, rate=0.04, kind="call")
iv = implied_vol_newton(target_price=2_400, spot=60_000, strike=65_000, tau=0.25, kind="call")
```

## Layout

```
src/optx/
  black_scholes.py   prices, Greeks, vectorised chain pricing, unit conversions
  implied_vol.py     Brent and Newton solvers, no-arbitrage bounds, identifiability
  smile.py           per-expiry smile fit: Huber IRLS, weight capping
  deribit.py         public REST client, throttling, symbol parsing
  chain.py           the pipeline: quotes -> IV -> smile -> mispricing
  cli.py             table / CSV / JSON output
tests/               165 tests, no network
examples/
  offline_demo.py    the whole pipeline on a synthetic chain
```

## Tests

```bash
pip install -e ".[dev]"
pytest              # 165 passed, 4 skipped
```

The suite asserts properties that must hold for any correct implementation, rather than
pinning to numbers this code produced — so it catches regressions instead of restating
them:

- **put–call parity**, `C − P = S − K·e^(−rτ)`, across strikes, and delta parity
  `Δc − Δp = 1`
- **every Greek against a central finite difference**, which is what pins the scaling
  conventions above
- **gamma and vega identical for calls and puts** on the same strike, as parity requires
- **monotonicity** — price increasing in σ, calls decreasing in K
- **price never below discounted intrinsic value**
- **implied-volatility round-trips** across five strikes × four volatility levels × both
  kinds × both solvers, including a deep-wing case where vega collapses and Newton must
  hand off to Brent
- **no-arbitrage refusals** — crossed books, prices above spot, expired contracts
- **smile recovery** from an exact quadratic, from Gaussian noise, and with a stale quote
  present, plus the assertion that the outlier *keeps* a large residual
- **flagging behaviour** end to end: a chain on its own smile flags nothing; a
  deliberately mis-marked contract is flagged and nothing else is; wide spreads,
  thresholds and open-interest floors each suppress a flag
- Network access is never required: a `FakeClient` replays the exchange's response shapes.

## Limitations

Stated plainly, because they bound what the output means:

- **European options, no dividends, constant rate.** Fine for Deribit's cash-settled
  European contracts; not a model for American exercise.
- **The smile is a quadratic in log-moneyness.** Three parameters capture level, skew and
  convexity. With the handful of liquid strikes a crypto expiry carries, a richer
  parameterisation (SVI, SABR) fits the noise — but for a dense, long-dated surface the
  quadratic will under-fit the wings.
- **No term structure.** Each expiry is fitted independently. Nothing enforces
  no-arbitrage *across* expiries (calendar spreads), so a flag on a far expiry is weaker
  evidence than one on the front.
- **Top of book only.** `get_book_summary_by_currency` gives best bid and ask. Depth is
  not consulted, so "edge exceeds the half-spread" is about the touch, not about size.
- **A flag is a question, not a trade.** It says a quote is off its expiry's fitted
  smile by more than the touch costs. Funding, margin, borrow, execution and the
  possibility that the market knows something the curve does not are all outside this
  tool.

## Licence

MIT — see [LICENSE](LICENSE).


---

### 📡 Follow

free trading signals — daily picks → https://194-242-56-10.sslip.io/m/gh
