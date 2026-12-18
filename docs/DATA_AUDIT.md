# Data audit, 2026-12-18 (holdings at 30 September 2026)

| check | result |
|---|---|
| Parsed loan rows with a cost, summed, against investments on the balance sheet | 32 of 45 funds with holdings within 3% before the fix below; one listed fund has no parsed holdings |
| Joint-venture schedules tagged like the fund's own loans | PNNT, PFLT, CGBD, WHF: removed by `forecast/holdings.py`, and each then adds up to within 1% |
| Still more than 3% from the balance sheet | TRIN 0.83, RAND 0.96, OBDC 1.07, SLRC 1.09, FSK 1.09, MSDL 1.13, HTGC 1.15, and GECC just outside; not explained |
| Principal in a foreign currency, which makes price (fair value / principal) meaningless | under 1% of the scored book; removed from `gap` |
| Net assets / shares outstanding against reported NAV per share | agrees within 2% for 43 funds; no share count found for the other 3 |
| Stored price is the close on the price date | all 46 |

Effect of the two removals on the headline: none at the precision reported. Figures built on share prices are kept
local.

Not done:
- Balance-sheet figures were not compared with a second source. SEC's company-facts service needs a contact email in
  `SEC_USER_AGENT`.
- Training data and the F1 loan population still contain the joint-venture and foreign-currency rows.

To know before reading a fund's figure:
- ICMB agreed to merge with BCIC in November 2026, so its price follows the deal. It is not in the gap table. F1's fund
  ranking would include it.
- TCPC's investments more than halved in the quarter after a portfolio sale.
- Only funds listed today are covered, so merged and delisted funds are missing from every return test.
