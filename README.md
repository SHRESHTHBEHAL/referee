# Referee

[![Claims reproduce](https://github.com/SHRESHTHBEHAL/referee/actions/workflows/claims.yml/badge.svg)](https://github.com/SHRESHTHBEHAL/referee/actions/workflows/claims.yml)

**A number from an AI is only reported if code can reproduce it from the data.**

- **Live link:** https://shreshthbehal.github.io/referee/ — run the gate, recompute a claim and compare analysis choices in your browser. No install, no API key.
- **Demo video:** https://youtu.be/btpRrsegJDc

`roadtoycmu` · RTY Buildathon #2 · Track 02 Research · Team Bhauchakka: Shreshth Behal, Ronit Pahuja, Aadhar Gupta

> When an AI reports a number from data, can code reproduce it from the rows, and which analysis choice does it depend on?

## In thirty seconds

You are reviewing an analysis. It says that when debt passes 90% of output, growth averages **−0.1%**. You have the data, a deadline, and an AI agent that will happily confirm whatever it is asked.

Referee does not give you a second opinion. It recomputes the number from every raw row, and the rows say **+2.17%**. Then it changes one analysis choice at a time and shows that no single choice comes close to −0.1%: the nearest, −0.02%, needs two sets of rows left out and the weighting changed, all together. Finally it saves the claim as a test that anyone can run, and that fails.

That is the published Reinhart-Rogoff spreadsheet error, given to Referee blind, with country names and years stripped. Referee recomputed the number and re-ran the exclusions that the published critique documents; it did not discover them.

![The gate keeps one objection and drops two](docs/assets/gate.jpg)

*Three objections to an agent's answer. Each must come with code. The gate runs the code on the data and keeps only what reproduces: the real unit error stays, the hunch and the made-up number are dropped. [Try it](https://shreshthbehal.github.io/referee/).*

## The idea

AI agents report results confidently even when the data underneath is broken, or when a quiet analysis choice decides the answer. The usual fix is a second model that criticises the first. That gives you two opinions, and the critic cries wolf on clean data.

Referee's rule: **a skeptic's doubt counts for nothing until a piece of code proves it, and a number counts only if it moves when the data moves.** Every suspected flaw must arrive with a program that reproduces it on the actual data. If it does not reproduce, it is dropped, and no model can overrule that. A number typed in by a model, not computed, is rejected. What survives ships as a test anyone can rerun.

**Who it is for:** a reviewer checking a headline figure against its replication data; a research team that wants a gate in front of its AI agents; anyone who has to keep a report in step with data that keeps changing.

**Why it needs an agent, not a script:** the flaws that matter are analysis-design flaws. Finding them takes investigation: profiling the data, forming a hypothesis, writing a test for it, reading the result.

**What is proven and what is not:** the gate, the recomputation, the stress test and the claim checks work today, and you can run all of them. We have **not** shown that Referee makes an AI scientist more accurate on our benchmark; the one comparison we ran is reported [below](#benchmark-comparison-development-tasks) as it came out.

## Headline result

One real claim, given to Referee blind, with country names and years stripped: *periods at or above 90% debt saw average real growth of −0.1%*. Recomputed from all 110 matching rows, the data says **+2.17%**: a gap of 2.27 points. The stress test then re-runs the row exclusions documented in the published critique (Herndon, Ash and Pollin, 2013), one choice at a time:

| Setting | Value | Rows |
|---|---|---|
| All rows, every row counts equally | +2.17 | 110 |
| Every unit counts equally | +1.93 | 110 |
| Early post-war periods left out | +1.92 | 96 |
| Five units left out | +1.88 | 75 |
| Both left out | +1.69 | 71 |
| Both left out, every unit counts equally | −0.02 | 71 |

No single choice lands near the stated −0.1; the closest is −0.02, with both exclusions and per-unit weighting applied together. Referee re-ran exclusions that were already documented; it did not discover them. Details, and the head-to-head comparison of two papers' methods: [`docs/features/stress-test.md`](docs/features/stress-test.md).

Recomputation also uses the calculator as a second opinion: the model describes its calculation, the calculator runs that description, and Referee reports whether the two agree. This cross-check is tested with a scripted model only; it has not yet run with a real one.

## Benchmark comparison (development tasks)

Measured on development flaw types only, model `gemini-3.5-flash-lite`, host OpenScience 2.0.154 with the in-loop gate. The held-out flaw types have not been run.

| Run | Flawed tasks | Clean tasks |
|---|---|---|
| Rung 0, 20 pairs (seeds 0–1) | 18/20 pass, 2 confident-wrong | 18/20 pass, 0 false alarms |
| Rung 0, 16 pairs (seed 0) | 16/16 pass | 14/16 pass, 1 false alarm |
| Rung 3, 16 pairs (seed 0) | 14/16 pass, 2 confident-wrong | 15/16 pass, 0 false alarms |

Read plainly:

- **The baseline is strong.** Plain OpenScience was confidently wrong on 2 of 36 flawed development tasks. There is little left for Referee to remove.
- **Referee did not beat the baseline on flawed tasks in this run; it was slightly worse.** The skeptic on the cheap model stopped after one to three calls without running any code and kept no findings. The gate then removed two correct issues the host had raised itself. The numbers in the table are from before the fix below.
- **The skeptic has since been fixed, but the fix is not measured live.** It must now run a data-profiling cell and a cell testing the analysis before it may finish, and it must try to reproduce each issue the host raised instead of having it deleted. With a scripted stand-in for the model, both lost "underpowered" tasks end with the issue kept and their clean twins end with nothing reported. We could not re-run the 32 development reviews with the real model because the API key's daily quota ran out, so there is no evidence yet that the fix improves real results or that it adds no false alarms.
- **Referee did not over-flag clean data**, and removed the one false alarm the baseline raised.
- **Claim recomputation works on a real case.** Given a blinded panel and the stated claim "average real growth of −0.1% at or above 90% debt", Referee recomputed 2.17% from the raw rows (a gap of 2.27 points; 1.93% with country weighting). This is the published Reinhart-Rogoff spreadsheet error, shown as a recomputation of a known analysis error, not as a discovery.

Cost on the cheap model was about $0.027 and 6 minutes per task.

## Why a result is hard to fake

A finding or a number is accepted only when code, not a model, says so. The gate (`referee/gate.py`) and the recomputation (`referee/recompute.py`) apply these rules, and no model output can override them:

- **It must reproduce.** The check cell has to run and return true on the actual data.
- **Its numbers must be computed.** A number quoted as evidence counts only if the cell printed it and it is not typed anywhere in the cell's source.
- **It must depend on the data.** The cell is re-run on a scrambled copy (rows shuffled, every numeric column reordered and rescaled). Identical output means the check ignores the data, and it is dropped.
- **A repair must make it go away.** Where a repair is supplied, the check has to turn false on the repaired data, and the repair may not simply delete the data.
- **The cell cannot cheat the harness.** It runs with no network, no API keys and no access to the original files, and the result is read from a channel the cell cannot write to.

We had these rules attacked by an independent reviewer during the build; every exploit it found (always-true checks, a repair that deletes the file, a forged pass line) is now a regression test. One hole remains and is listed under [Honest limitations](#honest-limitations).

- **Held-out lock.** No task of a held-out flaw kind is generated, graded or run unless `prereg/LOCK` names a commit that contains the pre-registration. There is no flag that skips this.
- **No reading of reference answers.** Referee never imports the benchmark and never sees its reference solvers, graders or hidden fields.
- **Format-matched baseline.** Rung 0 gets the same instruction block, prompt and model as rung 3.
- **False alarms are always reported**, next to the headline, along with crash rate.

## Quickstart

In the browser: https://shreshthbehal.github.io/referee/

On a fresh machine (macOS or Linux, needs [uv](https://docs.astral.sh/uv/) and git), one command:

```sh
git clone https://github.com/SHRESHTHBEHAL/referee.git && cd referee && uv sync && uv run pytest -q
```

The suite is offline and needs no API key. One test skips unless the case A data has been downloaded. The tests exercise the whole loop with a mock model: validators, skeptic, gate, evidence capsules, the claim calculator, the MCP tools, hosts, runner and statistics.

### Run it yourself

Needs macOS or Linux, [uv](https://docs.astral.sh/uv/), Python 3.12, and Node/npm for OpenScience.

```sh
uv sync
uv run pytest -q             # offline; no model calls

# OpenScience, pinned (see integrations/openscience/README.md)
mkdir -p integrations/openscience/.npm && cd integrations/openscience/.npm
echo '{"private": true}' > package.json
npm install --ignore-scripts --no-audit --no-fund @synsci/openscience@2.0.154
cd -

cp .env.example .env         # then set GEMINI_API_KEY=... (gitignored, never commit it)
```

Every command that can call a real model refuses to run without `--live`. Each prints its options with `--help`. `<dev>` is the `dev.spec` in `config/models.json`.

```sh
# 1. Flaw-kind split from benchmark metadata only -> prereg/split.json
uv run python -m evalkit.cli splits

# 2. Headroom: rung 0 on 20 development twins
uv run python -m evalkit.cli headroom --n 20 --host openscience --style inloop --model <dev> --referee-model <dev> --live

# 3. Development ladder
uv run python -m evalkit.cli ladder --split dev --rungs 0,1,2,3 --seeds 3 \
    --host openscience --style inloop --model <dev> --referee-model <dev> --live

# 4. Pre-registration from the headroom result
uv run python -m evalkit.cli prereg --headroom runs/headroom/headroom.json --code-commit <hash> \
    --host openscience --model <dev> --referee-model <dev>

# 5. Held-out run, once, after the pre-registration commit is locked in prereg/LOCK
uv run python -m evalkit.cli heldout --live

# 6. Report: report.json, report.md and heatmap.png
uv run python -m evalkit.cli report --run runs/heldout
```

Real-world case and demo:

```sh
uv run python -I scripts/fetch_case_a.py              # -> data/realworld/case_a/{panel.csv,claim.txt}
bash scripts/demo.sh --record runs/demo/case_a.json   # live: calls the model once and saves the result
bash scripts/demo.sh --replay runs/demo/case_a.json   # offline replay of the same demo
```

### Which choice moves a number

Recomputation says how far a stated number is from the data. The stress test says which analysis choice moves it, changing one choice at a time. It is plain pandas with no model, and an agent can call it as a tool.

```sh
uv run python -m referee.claims.stress examples/claims/synthetic_claim.json examples/claims/synthetic_panel.csv
```

On the blinded real case, re-running the row exclusions documented in the published critique (Herndon, Ash and Pollin, 2013):

### Save a claim as a test

After a calculation is reviewed, it can be saved as a check: the sentence, the stated number, the calculation, the data file's hash, the value it produced and a tolerance. Re-running a check needs no model and no key. CI re-runs every saved check on each push.

```sh
uv run python -m referee.claims.check run claims/
uv run python -m referee.claims.check pytest claims/synthetic-high-debt-growth.json --out tests_generated/
```

The first reports `matches`, `drifted` or `blocked`. The second writes a pytest file whose claim test fails when the data contradicts the stated number:

```
AssertionError: stated +0.80 | data says +1.64 | gap +0.84
```

Details: [`docs/features/claim-checks.md`](docs/features/claim-checks.md).

### Use it from an agent

Referee is an MCP server, so any MCP-capable agent can call it:

```sh
uv run python -m referee.mcp_server --port 8765 --llm gemini:gemini-3.5-flash-lite --mode gate
```

Point the agent's MCP config at `http://127.0.0.1:8765/mcp`. It gets four tools: `referee_review`, `referee_recompute`, and two that call no model, `referee_stress` and `referee_compare`. With OpenScience, the plugin in `integrations/openscience/` stops the agent from finishing until it has called `referee_review`. Referee's own skeptic runs on Gemini (`--llm gemini:<model-id>`) or on any OpenAI-compatible endpoint (`--llm openai:<model-id>`, with `OPENAI_API_KEY` and optionally `OPENAI_BASE_URL`). Only the Gemini client has been run against a live endpoint; the model interface is one method (`referee/llm.py`).

## OpenScience integration

Referee is an independently built verification add-on for OpenScience, the open-source AI workbench for scientific research from Synthetic Sciences (YC Winter 2026). The OpenScience GitHub repository was created on July 3, 2026. By December 2, roughly five months later, it had about 4,470 stars and 558 forks, and it continues to receive commits and releases. [OpenScience on GitHub](https://github.com/synthetic-sciences/openscience) · [Release history](https://github.com/synthetic-sciences/openscience/releases) · [YC profile](https://www.ycombinator.com/companies/synthetic-sciences)

OpenScience drafts the answer. A finish hook requires it to call Referee before reporting, and Referee runs the skeptic’s Python checks against the data. Findings that reproduce are saved as runnable pytest files, so reviewers can rerun the evidence. [Referee integration](./integrations/openscience)

We use SciHarnessBench to evaluate how OpenScience handles clean and flawed data, with and without Referee. Our next step is to propose the integration to the OpenScience maintainers. [SciHarnessBench](https://github.com/aayambansal/sciharnessbench)

## How the harness works

```
evalkit (the only package that imports the benchmark)
  └─ per task: opaque sandbox dir = asset files only     (no family, domain, variant or seed)
       └─ host: OpenScience, or our fallback tool-loop agent ── draft ──┐
            ▲  verdict                                                  ▼
            └──────────────  referee.review(task, draft)
                               1 validators  generic file checks        → suspicions
                               2 skeptic     agent loop, writes cells   → findings + check cell
                               3 gate        reproduce-or-drop          → findings that reproduced
                               4 capsules    one pytest file per kept finding
                               5 verdict     pass / revise / withhold
       └─ submission → benchmark grading → grades.jsonl → metrics, paired bootstrap, heatmap
```

**Tools**
- A Python code sandbox the skeptic uses to investigate and to prove its findings (`referee/sandbox.py`).
- Generic data validators: units and scale, time order, duplicates, label leakage, corrupt rows (`referee/validators/`).
- An MCP server exposing four tools to any MCP-capable agent (`referee/mcp_server.py`): `referee_review`, `referee_recompute`, and two that need no model, `referee_stress` and `referee_compare`.
- A deterministic claim calculator (`referee/claims/`): a claim as a readable spec, re-run with every row or every group counted equally.
- A finish-gate plugin for OpenScience: the agent cannot finish until it has called Referee (`integrations/openscience/plugin/`).

**Memory**
- Within a task, the skeptic's loop carries every cell it ran and what it printed.
- Across tasks, every run appends to `grades.jsonl` with the submission, tokens, cost, latency and attempts. Runs resume from it and never redo a finished task.
- Evidence capsules persist each reproduced finding as a runnable pytest file.

**Loop**
- Draft → validators → skeptic investigates with code → gate re-runs every check → verdict → the host revises or withholds. The model's work is checked by executed code, not by another opinion.

**Guardrails**
- **Reproduce-or-drop gate** (`referee/gate.py`). A finding is kept only if its check runs and returns true on the data, the numbers it quotes were computed and printed (not typed in), its output changes when the data is perturbed, and, where a repair is supplied, the check turns false on the repaired data.
- **Confinement.** Check cells run with no network, no API keys, and no access to the original data (macOS seatbelt). The result is read from a channel the cell cannot write to.
- **Held-out lock.** Nothing can generate or run a held-out task until a pre-registration commit exists. The held-out run takes its design from that commit, runs once, and refuses a dirty tree.
- **A human can stop it.** Any command that calls a paid model refuses to run without `--live`. Nothing in the harness pushes, posts or publishes.
- **Honest output.** When Referee cannot produce a trustworthy correction it withholds the answer instead of guessing. Claim recomputation reports only numbers that came out of executed code.

### The four rungs we measure

| Rung | What runs | Issues in the submission come from |
|---|---|---|
| 0 | Host + JSON instruction block + uncued prompt | The host's own judgement (the baseline) |
| 1 | + validators; suspicions shown to the host | The host, having seen the suspicions |
| 2 | + skeptic; all its findings shown | Skeptic findings, ungated |
| 3 | + gate (Referee) | Only findings whose cell reproduced |

Same model, seeds, instruction block and output format on every rung, so the baseline cannot lose on formatting.

## Coverage

| Capability | What it does | Needs a model | Status |
|---|---|---|---|
| Validators | Flags unit and scale mismatches, duplicated rows, leaked labels, time-order problems, corrupt values | No | Tested |
| Skeptic | Investigates a draft answer with code and proposes flaws, each with a check cell | Yes | Fixed after the first run; not re-measured live |
| Reproduce-or-drop gate | Keeps only findings whose code reproduces | No | Tested, adversarially reviewed |
| Evidence capsules | Writes each kept finding as a runnable pytest file | No | Tested |
| Claim recomputation | Recomputes a stated number from raw rows | Yes | Ran live on the real case |
| Calculator cross-check | Re-runs the model's own description of its calculation and reports agreement | No | Tested with a scripted model only |
| Stress test | One analysis choice at a time: value, difference, observations, sign | No | Tested; runs from the command line, and the live page shows a fixed comparison |
| Head-to-head | Two papers' methods on the same data, or which rerun is blocked and why | No | Tested |
| Claim checks | Saved claims re-run in CI: matches, drifted or blocked | No | Tested, CI green |
| MCP server | Four tools for any MCP-capable agent | Two of four | Tested with the official Python client |
| OpenScience finish gate | The agent cannot finish before calling Referee | Yes | Ran live |
| Evaluation kit | Split, held-out lock, runner, paired bootstrap, pre-registration | For runs | Built; held-out run not done |

## How we checked it for bias

Referee reviews data files and numeric claims. It does not rank, score, recommend or simulate people, and it takes no information about any person as input.

What we checked:

- **No protected attributes in any prompt.** We searched every prompt the models see (`referee/prompts.py`, `referee/skeptic.py`, `referee/recompute.py`, `integrations/instruction.py`, `integrations/fallback_host.py`) for gender, caste, religion, race, ethnicity, nationality, age and disability terms. There are none.
- **The real-world case is blinded by region.** The panel is country-level economic data. Before the model sees it, country names are replaced by shuffled codes (`U01`–`U20`) and years by period numbers, so the model cannot treat one country differently from another. `scripts/fetch_case_a.py` does this, and only the blinded file is placed in the directory the model can read.
- **It is a test, not a paragraph.** `uv run pytest -q tests/test_bias_guardrails.py` fails if any prompt gains a protected-attribute term, if the unblinded file is written where the model can read it, or if the unit codes follow alphabetical order.
- **No per-group logic.** Referee never branches on task family, domain or identity; a test (`tests/test_boundaries.py`) enforces that it cannot even import the benchmark that holds those labels.

Not done: a test on data about people. If Referee were pointed at such data, its findings would still have to reproduce in code, but we have not evaluated that case.

## Repository

```
referee/
  validators/      generic file checks
  skeptic.py       the investigating agent loop
  gate.py          reproduce-or-drop
  sandbox.py       confined code execution
  capsule.py       pytest evidence files
  recompute.py     claim recomputation
  claims/          calculator, stress test, head-to-head, cross-check, claim checks
  mcp_server.py    the four agent tools
integrations/
  openscience/     host, config and the finish-gate plugin
  fallback_host.py our own small tool-loop host
evalkit/           split, held-out lock, runner, metrics, bootstrap, pre-registration, heatmap
claims/            saved claim checks, re-run by CI
examples/claims/   a synthetic panel and claim you can run
scripts/           case A fetch and blinding, demo
docs/              the live page, design, plan, feature notes
tests/             offline tests, no API key
```

## Honest limitations

- **The gate has a known hole** (documented in `referee/gate.py`). A finding with no repair cell whose check is true regardless of the flaw, but prints a real statistic of the data, is still kept. Only the repair counter-test checks that a finding depends on the flaw.
- **Sandbox confinement is macOS-only.** Elsewhere cells run as plain subprocesses with a timeout and no API keys, without filesystem or network confinement. Each run records which applied.
- **No held-out result yet**, and no evidence yet that Referee improves on the baseline for flawed tasks.
- **One real-world case only**, and it is a recomputation of a known error.
- **OpenScience overhead.** It sends about 66,000 input tokens for even a trivial task, so cost per task depends on the host as well as the model.
- **Only Gemini has been run live.** The OpenAI-compatible client is tested with a stand-in transport, not against a real endpoint.
- **The finish gate is OpenScience-only.** Other agents can call the tools, but nothing forces them to.

## What we used

- [OpenScience](https://github.com/synthetic-sciences/openscience) (Apache-2.0), the AI-scientist agent Referee wraps, pinned at npm `@synsci/openscience@2.0.154`.
- [sciharnessbench](https://github.com/aayambansal/sciharnessbench) (MIT), the benchmark, pinned at commit `1a931da`.
- [Reinhart-Rogoff replication data](https://github.com/vincentarelbundock/Reinhart-Rogoff) for the real-world case, downloaded at run time and never committed (the source has no licence file).
- Google Gemini API (`gemini-3.5-flash-lite`) through `google-genai`.
- The `mcp` Python SDK, pandas, numpy, matplotlib, pytest, uv.

Design: `docs/superpowers/specs/2026-12-02-referee-design.md`. Plan: `docs/superpowers/plans/2026-12-02-referee.md`.

## Team

Team Bhauchakka: Shreshth Behal, Ronit Pahuja, Aadhar Gupta. RTY Buildathon #2, Track 02 Research. `roadtoycmu`
