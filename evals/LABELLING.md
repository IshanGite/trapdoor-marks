# Labelling rubric: are the two sides the same company?

**Provenance.** This file was written on 2026-11-28, after the labels in `marks_pairs_v1.csv` and
`marks_pairs_v2_holdout.csv` were made (2026-11-18). It was reconstructed from `audit.py`, the labels and the
labellers' notes. It was not a fixed protocol that the labelling is known to have followed line by line. The
existing labels are AI-assisted and have not been audited by a human.

## The question

Each row is one borrower name, at one quarter-end, matched across two managers. The question is whether
`idents` and `idents_b` refer to the same borrower. It is **not** whether they are the same loan: matching is at
borrower level.

## `label`

| label | use when | examples from the review |
|---|---|---|
| `same` | Same company, or entities in one corporate family: legal-form, punctuation or deal-shell variants | `Zarya Holdco, Inc.` / `Zarya Intermediate, LLC`; `NWN Corporation` / `NWN Parent Holdings LLC` |
| `different` | Two unrelated companies merged by name normalisation | `Maverick Acquisition, Inc.` / `Maverick Bidco Inc.`; `Neptune BidCo` / `Neptune Holdings, Inc. (dba NexTech)` |
| `unsure` | The identifiers do not settle it and you cannot confirm it from the filings | `Team Acquisition Corporation` / `Team, Inc.` |

A shared first word is not enough for `same`. Spread and maturity are supporting evidence only: Astra's two
unrelated companies had spreads 46 bp apart.

## `instrument_mismatch`

`true` when the company matches but one manager holds a different kind of instrument, for example only the
revolver, or unsecured debt, against the other's term loan. It does not change `label`. It matters because the
price gap may then reflect the instrument rather than a disagreement.

## Samples

| file | rows | how drawn |
|---|---|---|
| `marks_pairs_v1.csv` | 240 | 120 pairs with a gap of 5 points or less and 120 above 5 (`audit.review_sample`, seed 7) |
| `marks_pairs_v2_holdout.csv` | 44 | one pair per borrower, gap above 5, borrowers not in v1, drawn after the shell-word fix |

v1 was drawn before the fix, so its `different` rows describe the old matcher. v2 is the better estimate for
the current one. The code that drew v2 is not in the repository.

## Human audit

1. Fill `human_label` (`same`, `different`, `unsure`) and optionally `human_note` in
   `marks_pairs_v2_blind.csv`. It leaves out the AI's labels and notes. Do not open the labelled file first.
2. Compare, from the repository root:

```bash
python - <<'EOF'
import csv
key = ("ddate", "key", "manager", "manager_b")
ai = {tuple(r[k] for k in key): r["label"] for r in csv.DictReader(open("evals/marks_pairs_v2_holdout.csv"))}
rows = [r for r in csv.DictReader(open("evals/marks_pairs_v2_blind.csv")) if r["human_label"]]
diff = [(r["key"], ai[tuple(r[k] for k in key)], r["human_label"]) for r in rows if r["human_label"] != ai[tuple(r[k] for k in key)]]
print(f"{len(rows)} labelled, {len(diff)} disagreements", *diff, sep="\n")
EOF
```

Keep both sets of labels. Report the agreement rate and the human precision figure, whatever they are.
Spreadsheet apps can reformat dates on save, which breaks the comparison, so keep `ddate` as `YYYY-MM-DD`.
