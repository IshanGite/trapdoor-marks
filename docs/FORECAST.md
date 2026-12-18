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

`results/forecast_nowcast.json`; rebuild with `python -m trapdoor.forecast nowcast` (needs a Tiingo key). The specification
was committed before it was scored (`9f4a328`), but a software flag was chosen knowing that 2026 Q1 was a software shock.

Year-end marks reach EDGAR weeks after the quarter closes, so a forecast made in between can use the quarter's public
returns. The `nowcast` model adds a software flag, a senior-loan ETF return, and the flag times a software-equity ETF return.

| one quarter ahead, against own price | log-loss gain | 95% CI, by borrower | 95% CI, by date |
|---|---|---|---|
| software flag only | −0.0002 | (−0.0004, −0.0000) | (−0.0003, −0.0000) |
| with market returns | 0.0014 | (0.0008, 0.0019) | (−0.0005, 0.0044) |
| with market returns, last start date removed | −0.0002 | (−0.0005, 0.0002) | |

- **All of the gain comes from one quarter.** By the letter of the rule (interval by borrower) the model passes. It is not
  adopted, because without 2026 Q1 the gain is gone, and the interval that resamples dates includes zero.
- In that quarter it forecast 1.7%, against 0.8% for own price and 2.8% actual.
- It mostly says **when**, not **which**: AUC is 0.674 against 0.668.
- Software-labelled loans were marked down 5.8% of the time that quarter, all others 2.4%. But 58% of loan-quarters have no
  usable industry label, so the software part has hardly been tested.

It will run as a registered challenger beside own price, which stays the default.

## Market-implied loss

`python -m trapdoor.forecast implied` divides a listed BDC's discount to NAV by its investments per dollar of NAV:
the loss on the loan book that would justify the share price if credit were the only reason for the discount. Fees,
dividends, illiquidity and sentiment are also in there, so it is an upper bound on the priced credit loss. Output
stays local because it is derived from licensed price data.

`python -m trapdoor.forecast gap` sets each fund's one-year forecast, built from its own loans, beside that figure. The
two cover different horizons, so it also reports what share of the book would have to be marked down for the share price
to be right on credit alone.

## Is a deep discount an opportunity or a warning?

`python -m trapdoor.forecast relval`. Listed funds with a usable balance sheet and loan table, trading $2m+ a day:
251 fund-quarters, 30 funds, 11 quarter-ends from June 2023 to December 2025. Prices are read 75 days after quarter-end, once
the filing is public. Each specification was committed before its result existed (`9813419`, `0c4406a`). Output stays local;
the summary statistics are below.

**R1, buying cheap funds: failed.** The signal was the part of the discount that the fund's loans do not explain.

| signal, against next-quarter total return | mean rank correlation | 95% CI over dates | quarters positive |
|---|---|---|---|
| unexplained discount (the hypothesis) | −0.11 | (−0.29, 0.07) | 4 of 11 |
| plain discount (benchmark) | −0.21 | (−0.36, −0.06) | 2 of 11 |

Cheap funds kept falling. The sign is the opposite of the one specified, so the reverse trade is **not** claimed as a finding.
With this sample the test could only have detected a true correlation of about 0.2 or more.

**N1, the discount and the fund's own write-downs.** Written after seeing R1, on the same funds and dates, so it explains R1
rather than confirming it. Negative means a deeper discount comes before a larger fall in NAV per share.

| discount against NAV change | mean rank correlation | 95% CI over dates |
|---|---|---|
| **next quarter, given last quarter's NAV change, loans under 90, value / cost (primary)** | **−0.31** | (−0.42, −0.20) |
| next quarter, no controls | −0.49 | (−0.59, −0.38) |
| *checks added after seeing the primary result* | | |
| also given the previous three quarters' NAV change | −0.18 | (−0.34, −0.02) |
| the quarter after next, same controls as primary | −0.33 | (−0.52, −0.15) |
| the quarter after next, also given three quarters' NAV change | −0.20 | (−0.45, 0.05) |

- NAV per share moved by +0.6%, −0.8% and −1.6% a quarter for the third of funds with the smallest, middle and deepest discounts.
- **The market is not the only thing that knows.** A fund's own last three quarters of NAV change predicts the next one about
  as well as the discount does (0.52 against 0.49). The discount adds something to that history, but the margin is modest.
- Formation is about 15 days before the next quarter-end, so some of the "next quarter" fall has already happened, unreported. The
  quarter-after-next rows avoid that; with the longest controls their interval includes zero.
- NAV also falls when a fund pays out more than it earns, so this is not purely credit loss.
- Only funds listed today are included. Five to six funds whose filings repeat loans or list subtotals are left out.
- Eleven dates is few, and the same funds recur, so intervals over dates are likely too narrow.

**On commit order.** Commit dates are set by the author, so the history is a claim about order and not proof of it. It was also
rewritten once, on 2026-12-18, to remove commit-message trailers and some market returns derived from licensed prices. No code,
specification or reported score changed. The registered forecasts below will rely on public push times instead.

## Forecasts fixed in advance (not started)

Everything above looks backwards. [`specs/F1_DRAFT.yaml`](../specs/F1_DRAFT.yaml) sets out a forward test: four quarterly loan books,
each forecast by own price and by the market-return challenger, plus a ranking of listed funds by expected NAV cut. The files
are to be made public before most funds report, and scored once. The rules are a **draft** until registered.

- The challenger replaces own price only if its pooled gain is clearly positive **and** it wins in at least three of the four books.
  The exploratory test had the first without the second.
- `freeze` refuses to overwrite, to run on uncommitted code, or to use part of a quarter's market return. `score` refuses a file
  whose hash has changed.
- Rehearsed on the 2025-12-31 book: the freeze path finds 13,710 of the backtest's 13,781 loans under the same name, and
  only one probability differs from the backtest's by more than 0.001.
- The industry gap remains. In the 2026_11 release only about 14 of 167 filings tag an industry loan by loan, so the
  software flag stays as it was tested.
