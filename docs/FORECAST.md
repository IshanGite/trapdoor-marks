# Forecasting markdowns: first walk-forward

**Exploratory.** Run 2026-12-18. No forecast here was registered. Machine-readable:
`results/forecast_walkforward.json`; rebuild with `python -m trapdoor.forecast walkforward`.

**Question.** A loan is carried at 95 or above. Will it be marked down 5+ points within one quarter, or four?

## Result

| | events / loans | start dates | AUC, price bucket | AUC, own price | AUC, full model | log-loss gain, full over own (95% CI) |
|---|---|---|---|---|---|---|
| 1 quarter | 1,116 / 97,959 | 12 | 0.648 | 0.677 | **0.736** | 0.0004 (−0.0005, 0.0013) |
| 4 quarters | 3,541 / 64,260 | 8 | 0.630 | **0.664** | 0.644 | −0.0017 (−0.0040, 0.0006) |

AUC is averaged within start dates. Intervals resample borrowers.

- **The full model does not earn its place.** The design rule is a log-loss gain over own price whose interval
  excludes zero. Neither horizon passes. Own price stays the benchmark and the default forecast.
- It ranks better one quarter ahead, and had the better log loss at 9 of 12 start dates, but lost more on the last
  date than it had gained on most of the others. No interval was computed for the AUC difference.
- **Every model missed the size of the 2026 Q1 shock.** For loans held at 2025-12-31, 2.9% were marked down within a
  quarter against about 0.8% forecast. (First published as 3.1%, which wrongly left exited loans out of the actual rate only.) Markdowns hit the same software names at several lenders at once. A model fed
  only a fund's own past marks cannot see that coming; public loan and equity prices might.

## How loans are followed

In an earlier version, 39% of near-par loans could not be followed for a year. Three repairs:

1. Borrower names are linked within a BDC when the wording changes, but never if both names are on one schedule.
2. A price no longer needs the whole filing to reconcile, because it is a ratio. Results on reconciled filings only
   are similar (one-quarter AUC 0.696 own, 0.745 full).
3. Outcomes no longer need an interest rate, which non-accrual loans often stop reporting.

What remains is split into `exit` (gone from a schedule that was filed, mostly repayment but not verified) and
`censored` (cannot be judged; excluded). Counting exits as no event, or dropping them, gives the same conclusions.

A markdown must also show as a 3-point fall in fair value against cost. That removes changes caused by how par is
reported; 901 one-quarter cases were set aside by this rule in a version that still included CLO tranches.

## Limits

- Marks predicting marks: the outcome is the lender's own later opinion, not a realised loss.
- Twelve start dates, one shock. Intervals that resample borrowers understate shared, quarter-level risk.
- Exploratory linking rule: 45 random renames were read by eye by an AI assistant. There has been no human review.
- Borrower names are linked across the whole history, so a later filing can affect how an earlier training outcome is
  traced. Rebuilding every start date with only the schedules dated up to it leaves all starting prices identical and
  moves no AUC by more than 0.0005; the conclusions are unchanged. The freeze tool always works point in time.
- Start dates from 2026-03-31 are refused by the code. They belong to registered tests and forecasts.

## Do public markets help? Inconclusive

`results/forecast_nowcast.json`; rebuild with `python -m trapdoor.forecast nowcast` (needs a Tiingo key). The specification
was committed before it was scored (`ca8e4bc`), but a software flag was chosen knowing that 2026 Q1 was a software shock.

Year-end marks reach EDGAR weeks after the quarter closes, so a forecast made in between can use the quarter's public
returns. The `nowcast` model adds a software flag, a senior-loan ETF return, and the flag times a software-equity ETF return.

| one quarter ahead, against own price | log-loss gain | 95% CI, by borrower | 95% CI, by date |
|---|---|---|---|
| software flag only | −0.0002 | (−0.0006, 0.0000) | (−0.0005, 0.0001) |
| with market returns | 0.0013 | (0.0007, 0.0019) | (−0.0006, 0.0043) |
| with market returns, last start date removed | −0.0002 | (−0.0007, 0.0002) | |

- **All of the gain comes from one quarter.** By the letter of the rule (interval by borrower) the model passes. It is not
  adopted, because without 2026 Q1 the gain is gone, and the interval that resamples dates includes zero.
- In that quarter it forecast 1.7%, against 0.8% for own price and 2.9% actual.
- It mostly says **when**, not **which**: AUC is 0.681 against 0.677.
- Software-labelled loans were marked down 5.8% of the time that quarter, all others 2.6%. But 72% of loan-quarters have no
  usable industry label, so the software part has hardly been tested.

It will run as a registered challenger beside own price, which stays the default.

## Market-implied loss

`python -m trapdoor.forecast implied` divides a listed BDC's discount to NAV by its investments per dollar of NAV:
the loss on the loan book that would justify the share price if credit were the only reason for the discount. Fees,
dividends, illiquidity and sentiment are also in there, so it is an upper bound on the priced credit loss. Output
stays local because it is derived from licensed price data.
