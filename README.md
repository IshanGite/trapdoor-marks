# trapdoor-marks

**Do private-credit co-lenders' marks warn you about your own?** A 2x effect found in SEC filings, and what was
left of it after testing.

Business development companies (BDCs) report a fair value for every loan, every quarter. When several managers
lend to the same borrower, their marks can be compared. This repository does that from public filings.

## What survived and what did not

Follow the manager with the **highest** mark on a borrower's senior debt. Does its own mark fall 5+ points within
a year more often when a co-lender marks far below it?

| Test | Result | Verdict |
|---|---|---|
| Marks 5+ points apart vs within 1, same starting level | **2.09x** (95% CI 1.26–3.46) | holds in sample |
| Finer level control (0.5-point bins) | 1.90x (1.02–3.59) | holds in sample |
| Same level **and** same quarter | 1.82x (1.05–3.07) | holds in sample |
| Repaired input data (below) | 1.92x (1.22–2.78) | holds in sample |
| Start dates 2024 onwards only | 1.48x (0.72–2.69) | **not significant** |
| Holding the *median* mark fixed instead of the high mark | 1.25x (0.73–2.05) | **gone** |
| Holding the *lowest* mark fixed | 0.96x (0.56–1.64) | **gone** |
| **Out of sample:** own mark + co-lender gap vs own mark alone | no reliable gain | **fails** |
| Worst case for loans that stop being marked | 0.84x (0.51–1.20) | not robust to attrition |

**Bottom line.** There is an in-sample association, but no evidence that the co-lender's mark improves a forecast
of your own markdown out of sample. The mark's own level does most of the work: ranking loans by raw price alone
gives an out-of-sample AUC of 0.74–0.79, and adding the co-lender gap to a well-behaved benchmark **lowers** it.

The two rows that hold the median or lowest mark fixed matter for interpretation. For the highest marker, "wide
disagreement" and "a co-lender marks this low" are the same information once its own mark is fixed. These data
cannot show that spread of opinion matters in itself.

Details: [`docs/RESULTS.md`](docs/RESULTS.md). Known defects, including in the pre-registration:
[`docs/ERRATA.md`](docs/ERRATA.md).

## Forecasting markdowns (new, exploratory)

A walk-forward model of which near-par loans get marked down next. A richer model ranks better one quarter ahead
(AUC 0.74 against 0.68) but **fails** the log-loss test against own price alone, and every version missed the size of
the 2026 Q1 software shock.

Buying listed lenders that look cheap against their loans **lost money** in an exploratory test. Deep discounts came
before further cuts in the funds' own reported value instead, though a fund's own recent cuts predict that about as well. Details: [`docs/FORECAST.md`](docs/FORECAST.md).

## Pre-registration

The 2.09x claim was registered as **M1** ([`specs/M1.yaml`](specs/M1.yaml)) to be tested on start dates from
2026-03-31. It is left exactly as registered, but **it will not be a decisive test**: a data defect found later
removes most matched borrowers from its sample, its first evaluation has little statistical power, and its
statement that no outcome had been examined is not quite accurate. See the errata.

A repaired design is drafted in [`docs/M2_DRAFT.yaml`](docs/M2_DRAFT.yaml). It is **not registered**.

`registry/registry.jsonl` is a hash chain. It shows its entries are consistent with each other, not when they
were written.

## Data

| | |
|---|---|
| Source | SEC BDC data sets (XBRL Schedules of Investments); 23 files pinned by SHA-256 |
| Period | balance-sheet dates up to 2026-06-30 |
| Panel | 1.25M rows from 199 BDCs |
| Reconciliation gate | 2,029 of 3,862 filing-dates with a reported total pass (52.5%; 45.5% of all 4,459) |
| Managers | each BDC's investment adviser; 170 of 199 identified from filing text, the rest from fund names |

Matching precision in the wide-disagreement tail was reviewed on 44 borrowers: 42 same, 1 different, 1 unsure.
**These labels are AI-assisted and have had no human audit** ([rubric](evals/LABELLING.md)). The repaired matcher
has had no precision review.

## Run it

Python 3.11 or later.

```bash
pip install -e ".[dev]" -c constraints.txt
pytest
trapdoor-marks verify                      # registry chain, and M1's spec and code unchanged
```

Rebuild from SEC data (the SEC requires a contact in the user agent):

```bash
export SEC_USER_AGENT="Your Name you@example.com"
trapdoor-marks build && trapdoor-marks loans && trapdoor-marks dispersion && trapdoor-marks research && trapdoor-marks leadlag
```

`build` downloads only the pinned files and stops if the SEC now serves different bytes. Data after 2026-06-30 is
excluded on purpose, because it holds outcomes of the registered test.

The committed `results/` were produced from tables built on 2026-11-18; a from-scratch download and rebuild with
this packaging has **not** been run.

This is research on public filings. A difference between two managers' marks is not evidence that either is
wrong, and nothing here is investment advice.

Licensed under [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE), at your option.
