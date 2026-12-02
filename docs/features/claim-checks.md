# Claim checks: a paper's claim becomes a test anyone can run

A check is one JSON file in `claims/`. It holds the sentence, the number the paper **states**, the reviewed calculation (a `ClaimSpec`), the data file and its sha256, the number the calculation produced when the check was saved (**expected**), and a tolerance. Re-running a check answers two separate questions: does the calculation still give `expected` (`matches`, `drifted`, or `blocked` when the data file, a column or every matching row is gone), and does the stated number hold against the data (`claim_holds`)? No model is called and no API key is needed. Every message is built only from computed numbers.

```sh
uv run python -m referee.claims.check save --id ID --sentence "..." --stated 0.8 --spec spec.json --data data.csv
uv run python -m referee.claims.check run claims/        # exit 0 all match, 1 any drifted, 2 any blocked
uv run python -m referee.claims.check pytest claims/ID.json --out tests_generated/
```

CI (`.github/workflows/claims.yml`) runs `run claims/` on every pull request and push to `main`. A claim that does not hold is reported but does not fail CI. Only a drifted or blocked calculation fails it.

Real output on the synthetic panel (`claims/synthetic-high-debt-growth.json`):

```text
$ uv run python -m referee.claims.check run claims/
matches  synthetic-high-debt-growth  expected 1.64, recomputed 1.64 (28 rows, data unchanged)  |  claim does not hold: stated +0.80 | data says +1.64 | gap +0.84

$ uv run pytest tests_generated/ -q          # the generated file
E       AssertionError: stated +0.80 | data says +1.64 | gap +0.84
1 failed, 1 passed
```

Change one value so the mean moves by 0.12 and `run` exits 1 with `synthetic-high-debt-growth: expected 1.64, the data now produces 1.52. That exceeds the allowed difference of 0.05.` Delete the data file and it exits 2 with `blocked  synthetic-high-debt-growth  missing_file:...`.
