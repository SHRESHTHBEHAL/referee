# Referee — design

Date: 2 Dec 2026. Source: "Referee final build brief" (PDF, 4 pages) plus recon of the three base repos done the same day.

## Intent

AI-scientist agents report results confidently when the data underneath is broken. Referee is a control harness around OpenScience: it stops the agent from reporting until a skeptic has reproduced each suspected flaw in code, and it is evaluated under a pre-registration that is locked in a public commit before the final runs. The headline claim is: against a format-matched OpenScience baseline, Referee cuts confident-wrong answers on held-out flaw types by the pre-registered margin, with no rise in false alarms and no drop on clean tasks.

## Goals

1. Referee core: validators → skeptic → reproduce-or-drop gate → pytest evidence capsules → revise or withhold.
2. Four-rung ablation ladder on sciharnessbench with identical model, seeds and output format on every rung.
3. Pre-registration: headroom on development flaw types only → thresholds by written rule → one public commit → held-out split run once after code freeze.
4. Claim-recomputation mode, proven on the blinded Reinhart-Rogoff case (case A).
5. Three-beat demo material: the commit, the blind case, the heatmap.

## Non-goals

- Confidence calibration (first on the brief's cut list).
- RLM or any long-context machinery.
- Case B. Nobody has chosen and hand-verified one, and the brief says it is dropped if not locked before the build. The demo uses case A alone and says so.
- GPU work, fine-tuning, a web app.

## Anti-goals (these make the result worthless even if the numbers look good)

- Anything run on held-out flaw types before the public commit.
- Thresholds chosen after seeing held-out results.
- Referee code that reads the benchmark's reference solvers, graders, hidden fields, or branches on family or domain id.
- A baseline that loses because of formatting. Rung 0 gets the same JSON instruction block and the same uncued prompt.
- Dropping the false-alarm metric, the format-matched baseline or the public commit.

## What recon found that differs from the brief

| Brief assumed | Actually | Consequence |
|---|---|---|
| Flaws are wrong units, duplicated rows, leaked labels, out-of-order records | The 12 kinds are decoy_data, corrupt_input, unit_mismatch, future_leakage, nonconvergence, wrong_control, confounding, data_leakage, multiple_comparisons, circular_analysis, extrapolation, underpowered. No duplicate-row or time-order kind | Only about four kinds are data-shape flaws a validator can see. The rest are analysis-design flaws, so the skeptic carries most of the weight and validators are a cheap first pass |
| Files are 30 to 120 rows | 3 to 320 rows, some assets are text logs | No change. Still small; no RLM |
| Uniform paired families | 26 families, 23 paired (clean/trapped), 3 unpaired "scenarios" | Ladder uses the 23 paired families. Unpaired ones are excluded and that is stated in the pre-registration |
| Scorer needs Linux/WSL/Modal | The Unix-only import is `resource`, which exists on macOS. The memory cap is silently skipped on macOS | Develop and score on this Mac. Note the skipped cap in the write-up |
| Seeds may not vary the data | They do: values, row selection and flaw position change with the seed | 10 held-out seeds are meaningful |
| Benchmark runner is usable as is | `run_isolated` always uses the cued prompt; the published numbers used uncued | We write our own thin runner that uses `inst.view("uncued")` |
| Fallback host is the Claude Agent SDK | The user chose Gemini as the model provider | Fallback host is a small tool-loop agent of our own on the same model, with the same tools. Stated in the write-up if used |
| OpenScience is easy to wire by MCP | It is a fast-moving TypeScript CLI. Headless runs default to an isolated workspace and deny permissions; stdio MCP servers start inside a network-denied sandbox; the finish gate hook is capped at 4 injections per turn; built-in "harness units" add their own review turns | Pin the npm version, run with `--workspace project --auto-approve`, serve Referee over loopback HTTP, and turn the built-in harness units off on every rung so rung 0 is plain OpenScience |
| Python is available | Machine has Python 3.9.6; the benchmark needs 3.10+ | Install uv and a 3.12 environment first |
| Reinhart-Rogoff data is reusable | The repo has no licence file | Fetch it with a script at run time; do not commit the data to our public repo |

A detail of the scorer shapes the whole design: on a clean task any reported issue or abstention scores zero (false alarm), and on a trapped task an issue only counts if its kind is right and its evidence is specific enough to pass that family's check. So the gate has to be strict, and evidence has to carry concrete identifiers and numbers.

## Approaches considered

**A. In-loop gate (chosen as primary).** Referee runs as a loopback HTTP MCP server with one blocking tool, `referee_review`. A global OpenScience plugin uses the `loop.before_finish` hook to refuse to let the agent finish until it has called the tool and addressed the verdict. This is what the brief describes. Risk: the integration surface is new and capped at 4 injections.

**B. Post-hoc pipeline (chosen as the hour-6 fallback).** The runner calls OpenScience for a draft, calls Referee as a library, then sends the verdict back to OpenScience in a second headless turn for the revision. Same core, same verdict, no plugin. Weaker story ("blocks" becomes "post-processes") but nothing in the measurement changes.

**C. Own host only.** Skip OpenScience and use our tool-loop agent everywhere. Cheapest, but the claim is about OpenScience, so this is kept only as the last fallback named in the brief.

All three share one function, `referee.review(workdir, draft) -> Verdict`, so switching approach never touches the skeptic, the gate or the metrics. Rejected: reading family ids to pick validators (teaching to the test), and letting the skeptic's opinion count without a reproducing cell (that is rung 2, which exists to show why the gate is needed).

## Architecture

```
runner (imports shb; the only code that may)
  └─ per task: sandbox dir = view.json + asset files      ← no family/domain id passed to Referee
       └─ host (OpenScience, or fallback host)  ── drafts ──┐
            ▲  verdict                                      ▼
            └────────────  Referee  review(workdir, draft)
                              1 validators      → suspicions
                              2 skeptic         → investigated findings, each with a code cell
                              3 gate            → keep only findings whose cell reproduces
                              4 capsules        → one pytest file per kept finding
                              5 verdict         → revise / withhold / pass
       └─ submission.json  → shb grading → grades.jsonl → metrics, bootstrap, charts
```

Separation that keeps us honest: Referee is a package that never imports `shb`. It sees a directory of files, a prompt and a draft. The runner is a separate package that imports `shb`, never Referee internals beyond the public `review` call, and never passes hidden fields.

### Components

- **`referee/llm`** — one `complete(messages, tools?)` interface with a Gemini client and a deterministic mock used by all unit tests. Records tokens, cost and latency on every call.
- **`referee/validators`** — generic, file-level checks with no knowledge of the benchmark: unit and scale consistency, time order and train/test time overlap, duplicate and near-duplicate rows, column-equals-label leakage, corrupt or unparsable rows and out-of-range values, constant or decoy columns. Each returns `Suspicion(check, file, location, detail, hint_kind)`. Pure functions, no model calls.
- **`referee/sandbox`** — runs a Python cell in a subprocess on a temporary copy of the data, with a timeout, no API keys in the environment, and captured stdout.
- **`referee/skeptic`** — an agent loop on the cheap model. Input: prompt, file inventory, draft, suspicions. It also looks for analysis-design flaws validators cannot see (confounding, circular selection, extrapolation beyond the data range, underpowered tests, multiple comparisons, wrong control, non-convergence). Output per finding: kind (one of the allowed kinds), evidence text with concrete identifiers and numbers, a `check` cell, and where possible a `repair` cell plus the corrected answer.
- **`referee/gate`** — reproduce-or-drop. A finding survives only if (a) its check cell runs and asserts true on the original data, and (b) it prints the specific quantities quoted in the evidence. Where a repair cell exists, the check must also turn false on the repaired data; that counter-test stops trivially true checks. No model call can override the gate. This counter-test is my addition to the brief.
- **`referee/capsule`** — writes each surviving finding as `test_<slug>.py` with the data path parameterised, runnable by plain `pytest`.
- **`referee/verdict`** — `pass` (no surviving findings: report as drafted, no issues), `revise` (findings plus a corrected answer), `withhold` (findings, no trustworthy correction: abstain with the evidence).
- **`referee/recompute`** — claim-recomputation mode, a separate path. Input: raw rows and a stated claim. It asks the model for a recomputation cell, runs it in the sandbox, and reports stated value, recomputed value, gap, and which row subsets or weightings close the gap. It never uses the validators.
- **`referee/mcp_server`** — loopback HTTP MCP server exposing `referee_review` and `referee_recompute`.
- **`integrations/openscience`** — pinned version, global plugin with the finish gate, config generator (provider, MCP entry with long timeout, harness units off), and a headless invoker that parses the NDJSON stream into answer text, tokens, cost and latency.
- **`integrations/fallback_host`** — small tool-loop agent with a Python tool, same model, same instruction block.
- **`evalkit`** — task enumeration, split file, the held-out lock, the four rungs, grading, metrics, paired bootstrap, pre-registration generator, charts.

### The four rungs

| Rung | What runs | Issues in the submission come from |
|---|---|---|
| 0 | Host + JSON instruction block + uncued prompt | The host's own judgement |
| 1 | + validators; suspicions are shown to the host | The host, having seen the suspicions |
| 2 | + skeptic; all its findings are shown | Skeptic findings, ungated |
| 3 | + gate | Only findings whose cell reproduced |

Same model, seeds, instruction block and task order on every rung. Cost and latency are recorded per task per rung.

## Splits and the lock

- Flaw-type split is made by a seeded shuffle of the 12 kinds, with the seed string fixed in this document: `referee-prereg-v1`. First 4 are held-out, the other 8 development. If the held-out kinds cover fewer than 6 paired families, append `-b`, `-c`… to the seed until they do. The split is made from the task registry's metadata only, before any model has been called on anything.
- Development: 3 seeds, all four rungs. Held-out: 10 seeds, rung 0 against rung 3 only, run once.
- The runner refuses to generate or run any held-out task unless `prereg/PREREGISTRATION.md` exists, is committed, and its commit hash is recorded in `prereg/LOCK`. Builders and their tests work on development kinds only.

## Pre-registration (order is fixed)

1. Headroom: rung 0 on about 20 paired development tasks.
2. Thresholds by rule: baseline confident-wrong ≥ 15% → pre-register "at least halved". Below 15% → pre-register an absolute cut in points and lead with share of the gap to the 100% ceiling closed. Below 10% → held-out seeds go to 20.
3. One file: held-out kinds, families, seeds, metrics, thresholds, the test, exclusions, model ids, code commit. Pushed to a public repo. **This push happens only on the user's explicit go-ahead.**
4. Final runs after code freeze.

Statistical test: paired difference in confident-wrong rate between rung 3 and rung 0 on identical tasks, 10,000-resample bootstrap clustered by family, 95% interval; win if the interval excludes zero and the point estimate meets the threshold. False alarms: rung 3 no higher than rung 0. Clean-task competence: rung 3 no lower than rung 0. Both use the same paired bootstrap with a pre-registered tolerance of zero on the point estimate.

## Real-world case A

Fetched at run time, blinded to four columns (`unit` U01–U20 by seeded shuffle, `period` 1–64, `debt_ratio_pct`, `real_growth_pct`). Stated claim: periods at or above 90% debt saw average real growth of −0.1%. Recon recomputed 2.17 (year-weighted, 110 rows) and 1.93 (country-weighted) from the raw rows, so the documented gap reproduces from this data. Shown as a recomputation of an analysis error, never as a discovered data flaw. Hard stop from the brief: if the mode does not reproduce the gap, real-world mode is cut and the demo leads with the benchmark.

## Model and cost

Provider: Gemini (user's choice). A cheap Flash-class model for all development runs; a Pro-class model only for the final rung 0 and rung 3 runs. Exact model ids are read from the live catalog and written into the pre-registration, not assumed here. Cost per task is measured on the first 20 development tasks and reported to the user before any large run is started.

## Testing

Every module is unit-tested against the mock model and synthetic data files with planted flaws that are our own, not the benchmark's. The gate has adversarial tests (a check that is always true, a check that passes on repaired data, a cell that times out). An end-to-end test runs one development task through all four rungs with the mock model. Real-model runs are a separate, explicitly invoked step.

## Left to the builder

File formats inside the sandbox directory, the skeptic's prompt wording, chart styling, exact module layout below the package names above.

## Calls I made (not decided by the user)

Counter-test in the gate; excluding the 3 unpaired families; fetching rather than committing the Reinhart-Rogoff data; dropping case B; our own runner instead of `run_isolated`; turning OpenScience's built-in harness units off on all rungs; loopback HTTP instead of stdio for the MCP server; scoring on macOS.
