# Results

Machine-readable versions: `results/marks_results.json` (`trapdoor-marks research`) and `results/leadlag.json`
(`trapdoor-marks leadlag`). Everything here is **exploratory**: thresholds and tests were chosen with the data
open.

Two input sets are used throughout:

- **M1 inputs:** the pipeline exactly as registered.
- **Repaired inputs:** one first-filed reconciled filing per BDC and date; `Borrower | Instrument` identifiers
  split; percent-unit spreads rescaled; missing spreads no longer treated as conflicts (`repair.py`).

## 1. Disagreement between managers (M1 inputs)

| | value |
|---|---|
| Borrower-dates with 2+ managers | 6,128 (52 managers) |
| Median range across managers | 0.40 points |
| Range above 5 / above 10 points | 3.8% / 0.8% |

The series is unreliable from late 2025 under M1 inputs. Borrowers with 2+ managers by quarter:

| quarter-end | 2025-06 | 2025-09 | 2025-12 | 2026-03 | 2026-06 |
|---|---|---|---|---|---|
| M1 inputs | 563 | 474 | 201 | 58 | 21 |
| Repaired | 615 | 540 | 559 | 481 | 373 |

## 2. The original comparison

M1 inputs, start dates 2021-12-31 to 2025-06-30, four-quarter horizon, 190 wide-disagreement cases:
**2.09x** (CI 1.26–3.46). Excluding Audax, the largest outlier marker: 2.12x. Three or more managers: 4.99x.
Start dates 2021–2023: 2.85x. Start dates 2024 on: 1.48x (CI 0.75–2.96).

## 3. What the result is conditional on

Event rate for range above 5 over range at most 1, standardised on the variable named. The exploratory module
breaks ties by manager name and uses 1,000 bootstrap draws, so its figures differ slightly from section 2.

| held fixed | M1 inputs | repaired inputs |
|---|---|---|
| own (high) mark, 4 buckets | 2.09 (1.21–3.42) | 1.92 (1.22–2.78) |
| own mark, 0.5-point bins | 1.90 (1.02–3.59) | 1.77 (1.04–2.94) |
| own mark bucket x start date | 1.82 (1.05–3.07) | 1.64 (1.03–2.50) |
| median mark, 4 buckets | 1.25 (0.73–2.05) | 1.16 (0.75–1.69) |
| lowest co-lender mark, 4 buckets | 0.96 (0.56–1.64) | 0.90 (0.58–1.36) |
| 2024 on, own mark, 4 buckets | 1.48 (0.72–2.69) | 1.22 (0.62–2.05) |

An in-sample logistic regression with an own-mark spline and start-date effects gives a positive coefficient on
the gap to co-lenders (0.065 log-odds per point, z = 2.3 two-way clustered; repaired 0.076, z = 2.2). Thirteen
start dates is few for clustering by date.

## 4. Out of sample: the gain is not there

Predict the high marker's markdown from its own mark, with and without the co-lender gap. **Frozen:** fit on
outcome windows closed by 2023-12-31, test on start dates 2024-01 to 2025-06. **Expanding:** refit at each test
date on all windows closed by then. Two own-mark specifications: a spline and a straight line in the discount
from par.

| inputs | fit | AUC, raw price | AUC, own-mark model | AUC, + gap | log-loss gain (95% CI) |
|---|---|---|---|---|---|
| M1 | frozen, spline | 0.790 | 0.659 | 0.710 | 0.0022 (−0.0080, 0.0117) |
| M1 | frozen, linear | 0.790 | 0.797 | 0.771 | −0.0008 (−0.0110, 0.0082) |
| M1 | expanding, spline | 0.790 | 0.751 | 0.762 | −0.0017 (−0.0097, 0.0057) |
| M1 | expanding, linear | 0.790 | 0.779 | 0.750 | 0.0007 (−0.0073, 0.0081) |
| repaired | frozen, spline | 0.744 | **0.440** | 0.494 | 0.0063 (−0.0030, 0.0146) |
| repaired | frozen, linear | 0.744 | 0.759 | 0.645 | −0.0065 (−0.0156, 0.0019) |
| repaired | expanding, spline | 0.744 | 0.623 | 0.686 | −0.0017 (−0.0092, 0.0053) |
| repaired | expanding, linear | 0.744 | 0.755 | 0.709 | −0.0029 (−0.0107, 0.0045) |

- In **none of the eight runs** is the log-loss gain distinguishable from zero.
- AUC "gains" appear only where the own-mark model ranks **worse than the raw price itself**, so they reflect a
  weak benchmark, not information in the gap. The frozen spline on repaired inputs ranks worse than chance.
- With the linear benchmark, adding the gap lowers AUC in all four runs.

**A correction made after seeing test results.** The first version let marks above par enter the spline. Almost no
2022 training loan was marked above par, the model extrapolated, and it showed a large spurious gain for the gap.
Marks are now capped at par and two specifications are reported. This means the walk-forward is not a clean
untouched hold-out.

## 5. Loans that stop being marked

M1's design drops a case if the high marker never marks the loan again in the window. That happens more often
after wide disagreement (14.8% against 10.3%).

| treatment of vanished cases | lift (CI) |
|---|---|
| dropped (M1) | 2.09 (1.21–3.42) |
| counted as markdowns | 1.61 (1.21–2.03) |
| counted as non-markdowns | 2.00 (1.17–3.13) |
| worst case: non-markdown if wide, markdown if tight | 0.84 (0.51–1.20) |

The worst case is deliberately extreme. Repaired inputs: 1.49, 1.88 and 0.89.

## 6. Statistical power

| forward test | start dates | power if effect as full sample | power if effect as 2024 on |
|---|---|---|---|
| lift on repaired inputs | 4 / 6 / 8 / 12 | 0.43 / 0.59 / 0.71 / 0.87 | 0.08 / 0.10 / 0.11 / 0.15 |

M1's first evaluation has **one** start date. On history, its exact test passes on 1 of the 12 single dates that
had any wide-disagreement case. These estimates ignore shocks shared within a quarter and are optimistic.

## 7. Descriptive questions (M1 inputs)

- **Who moves in the next quarter?** In 1,244 pairs at least 2 points apart, the high mark closes 17% of the gap
  and the low mark 12%; difference +5 points (CI −11 to +23), not significant. Start dates before 2026-03-31 only.
- **House style** (deviation from co-lenders on the same borrower, in points): Morgan Stanley −0.29 (t −4.9),
  Blackstone −0.21 (t −2.5), Audax +1.60 (t 3.3), Monroe +0.57 (t 4.3), New Mountain +0.49 (t 6.1). Persistence
  across 2021–23 and 2024–26: Pearson 0.77, Spearman 0.46 on 13 managers, which is weak.
- **Unchanged marks** when every co-lender moved 2+ points: 0–13% of opportunities, with small counts.

These are relative statements about shared borrowers. They are **not** evidence of mis-valuation, and facility mix
(revolvers against term loans) is a known confounder.

## 8. Not claimed

That the co-lender's mark forecasts yours out of sample; that disagreement matters beyond price levels; that the
effect holds from 2024; that it is a trading signal; that matching precision is human-verified; that any manager
is mis-marking.
