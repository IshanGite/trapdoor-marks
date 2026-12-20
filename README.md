# TRAPDOOR

**A research engine for the private loans nobody can see a price for.** It rebuilds 1.25 million holding records from SEC
filings, compares what rival lenders say the same company's debt is worth, and tests whether any of it predicts trouble.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/pluralsight-dark.svg">
  <img src="docs/img/pluralsight-light.svg" alt="Value of Pluralsight senior debt per 100 owed, by manager. In December 2023 Golub reported 99 and Ares 89. By June 2024 every manager was near 50.">
</picture>

In December 2023, Golub reported its Pluralsight loan at 99 cents on the dollar. Ares reported its own at 89. Six months later
every lender was near 50, and in August 2024 the [lenders took the company over](https://www.bloomberg.com/news/articles/2024-08-22/blue-owl-led-private-debt-group-takes-ownership-of-pluralsight).

**[Explore 330 borrowers and 41 managers →](https://ishangite.github.io/trapdoor-marks/)** Every value links to an SEC filing.

That is one case, picked with hindsight. The question behind this repository is whether it happens **often enough to use**.
Mostly it does not, and the tests below show exactly where each idea broke.

## What it found

| Question | Answer | Evidence |
|---|---|---|
| Does disagreement between lenders warn of a markdown? | **In old data, yes. As a forecast, no.** | 2.09x as many markdowns (95% CI 1.26–3.46), then no reliable gain out of sample |
| Can a richer model predict which loans are cut next? | **It ranks better and still fails.** | AUC 0.73 against 0.67 over 125,873 loan-quarters, but its probabilities are no better |
| Do public markets see it first? | **Once.** | All of the gain came from the 2026 Q1 software shock, so the model was not adopted |
| Is a lender trading far below its reported value a bargain? | **No, a warning.** | Buying the discount failed; deeper discounts came before cuts in reported value (rank correlation −0.38, CI −0.57 to −0.19) |

A fund's own recent cuts predict its next one about as well as the market discount does. Every result, including the ones that
failed, is in [`docs/RESULTS.md`](docs/RESULTS.md) and [`docs/FORECAST.md`](docs/FORECAST.md).

## How it works

```mermaid
flowchart LR
  A[23 SEC releases<br/>pinned by SHA-256] --> B[1.25M holding rows<br/>199 funds]
  B --> C{Adds up to the<br/>reported total?}
  C --> D[Same borrower<br/>across lenders]
  D --> E[Walk-forward<br/>forecasts]
  F[Share prices the funds<br/>report to the SEC] --> G[Loss implied by<br/>the discount]
  E --> H[Frozen, hashed<br/>forecast files]
  G --> H
  H --> I[Scored once, when<br/>the next filings arrive]
```

- **No looking ahead.** Each forecast trains only on loans whose outcome was already known. Rebuilding every past date from what
  had been filed by then moved no AUC by more than 0.0001.
- **No paid data.** Share prices, fund distributions and ETF returns all come from SEC filings, so every result can be rebuilt
  and shared.
- **Judged against the dumb answer.** A model has to beat the loan's own price, not a coin flip. Intervals resample whole
  borrowers, because the same company appears in many funds.
- **Methods committed before results.** For the discount and market tests, each specification was committed before its score
  (commit dates are self-reported; see [the note](docs/FORECAST.md)).
- **Forecasts that cannot be edited.** The freeze tool refuses to overwrite, and refuses uncommitted code. The scorer refuses a file whose hash has changed.
- **Messy data treated as the main problem.** Filings repeat loans, list subtotals, change formats between years, and report undrawn
  credit lines in ways that look like 60-cent loans. Known defects are listed in [`docs/ERRATA.md`](docs/ERRATA.md).

**Now live: a forecast whose hash breaks if anyone edits it.** On 20 December 2026, [`forecasts/2026-09-30`](forecasts/2026-09-30) published a markdown
probability for 14,519 loans at 136 funds, and a ranking of 29 listed funds by expected fall in net asset value. The funds' next quarter had not
closed yet. It will be scored once those filings are in, win or lose, under rules registered beforehand in [`specs/F1.yaml`](specs/F1.yaml).
Three more quarters follow.

**Sister project:** [trapdoor-engine](https://github.com/IshanGite/trapdoor-engine) reads the loan contract itself, finds the most a
borrower could legally take from its lenders, and proves the limit.

## Study 1 in detail: what survived and what did not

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
