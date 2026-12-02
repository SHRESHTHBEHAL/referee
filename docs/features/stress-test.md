# Claim stress test and head-to-head

Referee's recomputation says how far a stated number is from the data. The stress test says **which analysis choice moves it**. A claim becomes a small spec anyone can read (what is averaged, which rows count, how they are weighted), and Referee re-runs it changing one choice at a time. Everything is deterministic pandas: no model, no API key.

Two weightings are supported: every row counts equally, or every group counts equally (the mean of each group's mean).

## Run it

```sh
uv run python -m referee.claims.stress examples/claims/synthetic_claim.json examples/claims/synthetic_panel.csv
```

Output on the synthetic panel in this repo:

```
setting                                     value     diff   rows  groups
every row counts equally                    +1.64    +0.00     28      11
every unit counts equally                   +1.58    -0.06     28      11
leave out units U04, U06, U07, U10, U12     +0.94    -0.71     15       6
threshold at 100% instead of 90%            +1.77    +0.12     21       9

every unit counts equally: changes the estimate by 0.06 percentage points (+1.64 to +1.58, 28 observations). The sign stays positive.
...
The gap from the stated +0.80 is 0.84 percentage points.
No single change lands on the stated value.
```

Every sentence is built from the computed numbers. A change that sets two things at once is marked as a combination and is never described as a single choice. A calculation that cannot run (a missing column, no matching rows) is reported as blocked with the reason, not guessed.

## The real case

`scripts/fetch_case_a.py` downloads the public Reinhart-Rogoff replication data, blinds it, and writes claim files that encode the row exclusions **documented in the published critique** (Herndon, Ash and Pollin, 2013). The data has no licence and is never committed. On the blinded panel:

```
setting                                                      value     diff   rows  groups
all rows, every row counts equally                           +2.17    +0.00    110      10
every unit counts equally                                    +1.93    -0.23    110      10
leave out the early post-war periods                         +1.92    -0.25     96       8
leave out the five units                                     +1.88    -0.29     75       7
leave out both sets of rows                                  +1.69    -0.48     71       7
leave out both sets of rows and count every unit equally     -0.02    -2.19     71       7

The gap from the stated -0.10 is 2.27 percentage points.
No single change lands on the stated value.
The closest combination is "leave out both sets of rows and count every unit equally": -0.02, 0.08 points from the stated value.
```

So no single choice explains the published figure; it appears only when both exclusions and per-unit weighting are applied together. This is Referee re-running exclusions that are already documented. It did not discover them.

## Head-to-head

`referee.claims.compare.head_to_head(a, b, df)` takes two papers' claims as specs, re-runs both on the same table, and walks from one method to the other one field at a time. On the real case: the original method re-runs to −0.02 on 71 rows, the critique's to +2.17 on 110 rows; restoring the excluded rows moves the result by 1.96 points and switching the weighting by a further 0.23. If the two claims measure different outcomes or units, or a column is missing, it returns which rerun is blocked and why, and computes no steps.

Code: `referee/claims/calc.py`, `stress.py`, `compare.py`. Tests: `tests/claims/`.
