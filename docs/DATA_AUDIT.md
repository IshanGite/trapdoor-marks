# Data audit, 2026-12-18 (holdings at 30 September 2026)

| check | result |
|---|---|
| Parsed loan rows with a cost, summed, against investments on the balance sheet | 32 of 45 funds with holdings within 3% before the fix below; one listed fund has no parsed holdings |
| Joint-venture schedules tagged like the fund's own loans | PNNT, PFLT, CGBD, WHF: removed by `forecast/holdings.py`, and each then adds up to within 1% |
| Still more than 3% from the balance sheet | TRIN 0.83, RAND 0.96, OBDC 1.07, SLRC 1.09, FSK 1.09, MSDL 1.13, HTGC 1.15, and GECC just outside; not explained |
| Principal in a foreign currency, which makes price (fair value / principal) meaningless | under 1% of the scored book; removed from `gap` |
| Net assets / shares outstanding against reported NAV per share | agrees within 2% for 43 funds; no share count found for the other 3 |
| Share price in the filing against the market close that day, 2022-2026 | 537 of 542 within 0.5%; the rest are BBDC (two), OCSL before its split, GBDC and GECC |

Effect of the two removals on the headline: none at the precision reported. Share prices now come from the filings themselves (2026-12-20).

Not done:
- Balance-sheet figures were not compared with a second source. SEC's company-facts service needs a contact email in
  `SEC_USER_AGENT`.
- Training data and the F1 loan population still contain the joint-venture and foreign-currency rows.

To know before reading a fund's figure:
- ICMB agreed to merge with BCIC in November 2026, so its price follows the deal. It is not in the gap table. F1's fund
  ranking would include it.
- TCPC's investments more than halved in the quarter after a portfolio sale.
- A fund enters the return tests if its own filing said it was listed at the time, but only one fund that later merged qualifies.
- TSLX's filing tags net assets as negative and OXSQ's gives no investments total, so neither has an implied loss.
