# Errata (2026-11-28)

Found in review after M1 was registered on 2026-11-18. The registered spec, registry and the five code files M1
commits to are **unchanged**; `trapdoor-marks verify` checks this. Corrections are made in new code
(`repair.py`, `leadlag.py`) and reported here.

## The pre-registration

1. **"No outcome examined" is not accurate.** M1 says every in-sample computation had a horizon of at least two
   quarters. The "who moves" and "unchanged marks" analyses used **one-quarter** changes on all dates, so changes
   from 2026-03-31 to 2026-06-30 entered published aggregates (2 of 1,246 pairs in the first, plus its market
   adjustment and the second's counts). M1's own outcome, a four-quarter markdown, was not computed. The release
   code now restricts both analyses to start dates before 2026-03-31.
2. **The registration date is self-reported.** The hash chain has no third-party timestamp. Many 2026-09-30
   filings, which complete the interim look, were probably already public on 2026-11-18 (not verified). The local
   panel held a few rows with that balance date; their values were not examined.
3. **Low power.** The first evaluation has a single start date. See `RESULTS.md` section 6. No final sample or
   single look is fixed.
4. **The sample is badly reduced by defect 5.** Under the registered code only 58 borrowers have 2+ managers at
   2026-03-31 and 21 at 2026-06-30, against 563 at 2025-06-30. Neither of those two quarters has any borrower
   more than 5 points apart.

M1 will still be reported as registered, whichever way it goes. A result on that sample should be treated as
uninformative either way. Evaluating it means deliberately adding newer files to the manifest and raising the
cutoffs in `cli.py`.

## The data pipeline (registered code)

5. **Identifier format.** Many filers moved to `Borrower | Instrument | ...`, which the matcher does not split.
   By 2026-06-30, 48% of loan rows contain `|`.
6. **Double counting.** The loan table de-duplicates on identifier, not on filing. 241 BDC-dates combine several
   filings; 173 exceed the filer's reported total by more than 3% and 69 by more than 80% (net excess about 6% of
   reported fair value). The statement that the loan table reconciles was wrong, and its 416,708 rows are not all
   distinct positions.
7. **Spread units.** 2.5% of spreads are in percent rather than as a fraction.
8. **Missing spreads.** A pooled spread of 0/0 becomes NaN, which the conflict filter treats as a conflict, so
   some valid marks are dropped.
9. **Ties.** When two managers share the highest mark, the one followed depends on input row order.
10. **Bootstrap.** Draws with a zero denominator are discarded, which can distort intervals in small samples.
11. **Not point-in-time.** The latest filing wins for each date; 28.7% of loan rows come from filings more than
    200 days after the balance date.

Repairs for 5, 6, 7, 8, 9 and 11 are in `repair.py` and `leadlag.py`. The in-sample association is similar with
and without them (2.09x against 1.92x). Repaired inputs show more markdowns for 2025 start dates, whose follow-up
runs into the quarters affected by defect 5; whether those extra events are all genuine has not been checked.

## Tooling

12. The earlier `build` command fetched whatever the SEC listed and accepted a changed file by recording a new
    hash. It now fetches only pinned files and rejects a mismatch.
