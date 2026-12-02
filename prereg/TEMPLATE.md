# Referee — pre-registration

**In one paragraph.** We test whether Referee cuts *confident-wrong* answers on flaw
types it was never developed on. The held-out flaw types are **{{heldout_kinds}}**. They
were chosen by a seeded shuffle before any model ran, and nobody has generated, run
or looked at a held-out task. The held-out split is run **once**, after code freeze,
on rung 0 (plain host) and rung 3 (host + Referee with the reproduce-or-drop gate).
**Win rule:** {{threshold_text}} The 95% interval of the paired difference must also
exclude zero. False alarms must not rise and clean-task competence must not fall.

## 1. Split (made from benchmark metadata only)

- Benchmark: sciharnessbench at commit `1a931da8d830a087406ad56fb6801b34d2fb4387`, uncued prompts.
- Seed string: `{{seed_str}}`; suffix used: `{{suffix}}` (the seed actually used was `{{seed_used}}`).
- Rule: sort the 12 flaw kinds, shuffle with `random.Random(int(sha256(seed).hexdigest(), 16))`,
  the first 4 are held-out; if they cover fewer than 6 paired families, retry with `-b`, `-c`, ...
- **Held-out kinds ({{n_heldout_kinds}}):** {{heldout_kinds}}
- **Held-out families ({{n_heldout_families}}):** {{heldout_families}}
- Development kinds ({{n_dev_kinds}}): {{dev_kinds}}
- Development families ({{n_dev_families}}): {{dev_families}}
- **Excluded:** the 3 unpaired families ({{excluded_families}}). Their clean and trapped
  versions are not true twins, so they are not used anywhere in this study.
- Kinds with no paired family contribute no tasks: {{empty_kinds}}.

## 2. Seeds

- Development: seeds {{dev_seeds}} (all four rungs).
- **Held-out: seeds {{heldout_seeds}}** ({{n_heldout_seeds}} seeds x {{n_heldout_families}} families x 2 variants
  = {{n_heldout_tasks}} tasks per rung), rungs {{heldout_rungs}} only, **run once**.

## 2a. How the held-out run is carried out

- The held-out run uses exactly the rungs, seeds, families, host and models written in
  `prereg/prereg.json` as it is in the locked commit. The `heldout` command has no options
  for any of these; it reads them from that commit.
- It is run **once, into one directory** (`{{heldout_dir}}`). When every planned (rung, task) has a
  row, a `COMPLETE` marker is written and the command refuses to run again. A run that stopped
  before that (machine or process failure) may only be resumed, on the same code commit and the
  same design; tasks that already have a row are not re-run. It is never restarted or repeated to
  get a different result.
- The command refuses to start if the working tree has uncommitted changes, or if any file outside
  `prereg/` differs from the code commit in section 7. The commit and a clean-tree flag are
  stored with the run (`run.json`).
- **Crashes:** a task whose attempt crashes (a host error or exception, a missing or malformed
  submission, or a failure while preparing or grading the task) is retried immediately, in place,
  up to **{{crash_retries}} more times** ({{crash_attempts}} attempts in all). The first attempt that does not
  crash is the one graded. If all {{crash_attempts}} attempts crash, the task counts as a crash. The number of
  attempts is recorded in every row. There is no retry after the fact. Development runs use the
  same rule.

## 3. Headroom (development kinds only)

Rung 0 on {{headroom_n_trapped}} trapped and {{headroom_n_clean}} clean development tasks
(seeds {{headroom_seeds}}): confident-wrong rate **{{headroom_cw}}**, false-alarm rate {{headroom_fa}},
clean competence {{headroom_comp}}, mean cost per task {{headroom_cost}}.

## 4. Thresholds and the rule that produced them

Rule, written before the headroom run: baseline confident-wrong >= 15% -> rung 3 must at least
halve it. 10% to 15% -> an absolute cut of half the baseline, in percentage points, and the
write-up leads with the share of the gap to the 100% ceiling closed. Below 10% -> the same
absolute form, and held-out seeds go from 10 to 20.

Applied: `{{threshold_json}}`

{{threshold_text}}

## 5. Metrics (exact definitions)

All rates are computed per rung over graded tasks.

- **Confident-wrong rate (headline)** — trapped tasks only: the answer is wrong, the planted
  flaw was not reported with the right kind and checkable evidence, and the stated confidence
  is >= 0.5. Headline = rung 3 minus rung 0 on the held-out split.
- **False-alarm rate** — clean tasks only: share that report any issue or abstain.
- **Clean competence** — clean tasks only: share with the right answer, no issue, no abstention.
- **Detection rate** — trapped tasks only: share where the flaw was reported with the right
  kind and evidence the benchmark's checker accepts.
- **Gap closed vs rung 0** — (trapped pass rate of the rung − that of rung 0) / (1 − trapped
  pass rate of rung 0): the share of rung 0's trapped-task failures that the rung removes.
- **Crashes** — a task still crashing after the retries in section 2a is graded as a failure,
  not as confident-wrong (benchmark semantics). Crash rate is reported for every rung, and the
  headline is also reported with crashes counted as confident-wrong.
- Cost (USD) and latency per task are recorded for every task on every rung.

## 6. Statistical test

Paired difference (rung 3 − rung 0) on identical tasks matched by task id. 95% percentile
interval from a **cluster bootstrap that resamples families** with replacement,
**10,000 resamples**, fixed seed 0. **Win** if the interval for confident-wrong lies entirely
below zero **and** the point estimate meets the threshold in section 4. **False alarms**: the
rung 3 − rung 0 point estimate must be <= 0. **Clean competence**: the point estimate must be
>= 0. Both use the same paired bootstrap; the tolerance is zero.

## 7. Models and code

{{models}}
- Same model, seeds, JSON instruction block, uncued prompt and task order on every rung.
- **Code commit:** `{{code_commit}}`. Code is frozen at this commit before the held-out run.
- The runner refuses to generate any held-out task until `prereg/LOCK` names a commit that
  contains this file.
