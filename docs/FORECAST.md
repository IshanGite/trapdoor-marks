# Forecasting markdowns: first walk-forward

**Exploratory.** Run 2026-12-18. No forecast here was registered. Machine-readable:
`results/forecast_walkforward.json`; rebuild with `python -m trapdoor.forecast walkforward`.

**Question.** A loan is carried at 95 or above. Will it be marked down 5+ points within one quarter, or four?

## Result

| | events / loans | start dates | AUC, price bucket | AUC, own price | AUC, full model | log-loss gain, full over own (95% CI) |
|---|---|---|---|---|---|---|
| 1 quarter | 1,502 / 125,873 | 12 | 0.648 | 0.668 | **0.730** | 0.0006 (−0.0002, 0.0014) |
| 4 quarters | 4,581 / 81,666 | 8 | 0.623 | **0.655** | 0.640 | −0.0015 (−0.0033, 0.0005) |

AUC is averaged within start dates. Intervals resample borrowers.

- **The full model does not earn its place.** The design rule is a log-loss gain over own price whose interval
  excludes zero. Neither horizon passes. Own price stays the benchmark and the default forecast.
- It ranks better one quarter ahead, and had the better log loss at 8 of 12 start dates, but lost more on the last
  date than it had gained on any other. No interval was computed for the AUC difference.
- **Every model missed the size of the 2026 Q1 shock.** For loans held at 2025-12-31, 2.8% were marked down within a
  quarter against about 0.8% forecast. (First published as 3.1%, which wrongly left exited loans out of the actual rate only.) Markdowns hit the same software names at several lenders at once. A model fed
  only a fund's own past marks cannot see that coming; public loan and equity prices might.

## How loans are followed

In an earlier version, 39% of near-par loans could not be followed for a year. Three repairs:

1. Borrower names are linked within a BDC when the wording changes, but never if both names are on one schedule.
2. A price no longer needs the whole filing to reconcile, because it is a ratio. Results on reconciled filings only
   are similar (one-quarter AUC 0.700 own, 0.750 full).
3. Outcomes no longer need an interest rate, which non-accrual loans often stop reporting.
4. Many filers put the whole schedule row where the borrower's name belongs, and those loans were silently dropped.
   A fallback now reads the name out of the row. It follows a loan within one fund only, so the cross-lender tables
   and the explorer do not use it.

Repair 4 was made after the first run, the same day. It took one-quarter events from 1,116 to 1,502, moved the AUCs
by about 0.01 and changed no conclusion. It also raised the listed funds with a loan-level forecast from 29 to 40 of 46.

What remains is split into `exit` (gone from a schedule that was filed, mostly repayment but not verified) and
`censored` (cannot be judged; excluded). Counting exits as no event, or dropping them, gives the same conclusions.

A markdown must also show as a 3-point fall in fair value against cost. That removes changes caused by how par is
reported; 901 one-quarter cases were set aside by this rule in a version that still included CLO tranches.

## Limits

- Marks predicting marks: the outcome is the lender's own later opinion, not a realised loss.
- Twelve start dates, one shock. Intervals that resample borrowers understate shared, quarter-level risk.
- Exploratory linking rule: 45 random renames were read by eye by an AI assistant. There has been no human review.
- Borrower names are linked across the whole history, so a later filing can affect how an earlier training outcome is
  traced. Rebuilding every start date with only the schedules dated up to it changes 5 of about 124,000 matched starting
  prices (about 5% of rows end up under a different name and are not compared) and moves no AUC by more than 0.0001. The freeze tool always works point in time.
- Start dates from 2026-03-31 are refused by the code. They belong to registered tests and forecasts.

## Do public markets help? Inconclusive

`results/forecast_nowcast.json`; rebuild with `python -m trapdoor.forecast nowcast`. The specification
was committed before it was scored (`9f4a328`), but a software flag was chosen knowing that 2026 Q1 was a software shock. The ETF
returns are the funds' own monthly figures from Form N-PORT (`reference/etf_monthly_returns.csv`). They replaced a price vendor's on
2026-12-20, which changed no conclusion.

Year-end marks reach EDGAR weeks after the quarter closes, so a forecast made in between can use the quarter's public
returns. The `nowcast` model adds a software flag, a senior-loan ETF return, and the flag times a software-equity ETF return.

| one quarter ahead, against own price | log-loss gain | 95% CI, by borrower | 95% CI, by date |
|---|---|---|---|
| software flag only | −0.0002 | (−0.0004, −0.0000) | (−0.0003, −0.0000) |
| with market returns | 0.0012 | (0.0006, 0.0017) | (−0.0016, 0.0047) |
| with market returns, last start date removed | −0.0005 | (−0.0009, −0.0000) | |

- **All of the gain comes from one quarter.** By the letter of the rule (interval by borrower) the model passes. It is not
  adopted, because without 2026 Q1 the gain turns into a loss, and the interval that resamples dates includes zero.
- In that quarter it forecast 1.9%, against 0.8% for own price and 2.8% actual.
- It mostly says **when**, not **which**: AUC is 0.675 against 0.668.
- Software-labelled loans were marked down 5.8% of the time that quarter, all others 2.4%. But 58% of loan-quarters have no
  usable industry label, so the software part has hardly been tested.

It is not in the forward test: N-PORT reports a quarter's last month too late for a forecast made in January.

## Market-implied loss

`python -m trapdoor.forecast implied` divides a listed BDC's discount to NAV by its investments per dollar of NAV:
the loss on the loan book that would justify the share price if credit were the only reason for the discount. Fees,
dividends, illiquidity and sentiment are also in there, so it is an upper bound on the priced credit loss. The price is
the quarter-end one each fund reports in its own filing. On 30 September 2026, 39 listed funds could be read: the median traded 29%
below NAV, which implies a 13.3% loss on the book. The books themselves were marked 3.0% below cost.

`python -m trapdoor.forecast gap` sets each fund's one-year forecast, built from its own loans, beside that figure. The
two cover different horizons, so it also reports what share of the book would have to be marked down for the share price
to be right on credit alone. For the 34 funds with enough readable loans, the medians are 0.9% forecast and 12.5% implied.

## Is a deep discount an opportunity or a warning?

`results/forecast_discount.json`; rebuild with `python -m trapdoor.forecast relval`. Listed funds with a usable balance sheet, at least
20 loans and $200m of investments: 216 fund-quarters, 27 funds, 10 quarter-ends. Prices and distributions are the ones each fund reports
in its 10-Q or 10-K (`secprice.py`). Checked against market closes, 537 of 542 agreed within 0.5%. The specifications, R2 and N2,
were committed before they were run (`b7f5962`).

They replace R1 and N1, which used a price vendor whose terms do not allow keeping the data. The authors had seen those results,
so **this is a rerun on data anyone can check, not a fresh test.**

**R2, buying cheap funds: failed.** The signal is the part of the discount that the fund's loans do not explain, read at the
quarter-end after the book date.

| signal, against next-quarter total return | mean rank correlation | 95% CI over dates | quarters positive |
|---|---|---|---|
| unexplained discount (the hypothesis) | 0.01 | (−0.17, 0.19) | 5 of 10 |
| plain discount (benchmark) | −0.08 | (−0.28, 0.12) | 3 of 10 |

Long the third with the deepest unexplained discount and short the shallowest lost 2.4% a quarter after costs (−4.8%, 0.1%). R1 had found
the plain discount significantly negative. That did not survive, so neither direction is claimed. The test could only have detected a true
correlation of about 0.24 or more.

**N2, the discount and the fund's own write-downs.** Price and NAV are both read at the book date, before the outcome quarter starts.
Negative means a deeper discount comes before a larger fall in NAV per share.

| discount against NAV change | mean rank correlation | 95% CI over dates |
|---|---|---|
| **next quarter, given last quarter's NAV change, loans under 90, value / cost (primary)** | **−0.38** | (−0.57, −0.19) |
| next quarter, no controls | −0.54 | (−0.69, −0.39) |
| also given the previous three quarters' NAV change | −0.22 | (−0.43, −0.02) |
| the quarter after next, same controls as primary | −0.30 | (−0.48, −0.11) |
| the quarter after next, also given three quarters' NAV change | −0.04 | (−0.28, 0.20) |

- The primary is negative on all 10 dates, and between −0.43 and −0.32 when any one fund is dropped.
- NAV per share moved by +0.7%, −0.9% and −1.9% a quarter for the third of funds with the smallest, middle and deepest discounts.
- **The market is not the only thing that knows.** A fund's own last three quarters of NAV change predicts the next one about
  as well as the discount does (0.57 against 0.54). The discount adds something to that history for one quarter, and nothing
  visible for the quarter after.
- NAV also falls when a fund pays out more than it earns, so this is not purely credit loss.
- A fund enters if its own filing said it was listed at the time, so merged funds can appear. Only one does, so the test says little
  about funds that disappeared.
- June 2023 is missing because 14 funds qualified, one short of the minimum. 26 fund-quarters have no return, mostly because the filing
  gives no distribution.
- Ten dates is few, and the same funds recur, so intervals over dates are likely too narrow.

**On commit order.** Commit dates are set by the author, so the history is a claim about order and not proof of it. It was also
rewritten once, on 2026-12-18, to remove commit-message trailers and some market returns derived from a vendor's prices. No code,
specification or reported score changed. The registered forecasts below will rely on public push times instead.

## Forecasts fixed in advance (book 1 of 4 published)

Everything above looks backwards. [`specs/F1.yaml`](../specs/F1.yaml) sets out a forward test: four quarterly loan books,
each forecast by own price and by the full model as challenger, plus a ranking of listed funds by expected NAV cut. The files
are to be made public before most funds report, and scored once. The rules are **registered** in `registry/registry.jsonl`.

| Book | Published | Loans | Funds with loans | Listed funds ranked | Mean chance of a markdown next quarter | Within a year | Result |
|---|---|---|---|---|---|---|---|
| [2026-09-30](../forecasts/2026-09-30) | 2026-12-20 | 14,519 | 136 | 29 | 1.2% | 5.2% | not scored yet |

A markdown is a fall of 5 or more points in price, with value to cost down 3 or more. `meta.json` in each folder holds the SHA-256 of the forecast, of every input file and of the rules, and the code commit. The book was
built from the SEC's November 2026 release, the latest one out on that day.

- The challenger replaces own price only if its pooled gain is clearly positive **and** it wins in at least three books.
  In the backtest the full model ranked better but its gain could not be told from zero.
- `freeze` refuses to overwrite, or to run on uncommitted code. `score` refuses a file
  whose hash has changed.
- Rehearsed on the 2025-12-31 book: the freeze path finds 13,710 of the backtest's 13,781 loans under the same name, and
  only one probability differs from the backtest's by more than 0.001.
- No market data is needed: the fund ranking uses the price and NAV each fund reports for the book date.
