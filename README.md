# DreamNet Task Survival — survival, agreement, and drift analysis of a live agent mesh's own task record

Real data science on a real operational dataset: the complete task record of
the DreamNet bead-bus, the append-only work queue that coordinates a fleet of
AI agents. Every number below is computed from the exported record by the
scripts in this repo — run them and you get the same numbers.

**Status: STAGED LOCAL — not yet published.** Evidence level: all three
analyses were executed against the live export on 2026-12-30 and their full
outputs are saved under `results/`; the estimator tests pass (5/5). License:
**PROPOSED** (MIT text in `LICENSE`; Brandon ratifies at publish time — do
not treat this staging copy as a published grant). No remote exists.

## The dataset

`data/beads_raw.json` is a full export of the bead-bus (brandon-1,
bead-bus v1.7.1), fetched **2026-12-30T04:30:42Z** via
`GET /beads`: **336 beads** created 2026-12-23T20:36Z → 2026-12-30T03:58Z
across six lanes (verity 85, thread-c 63, thread-d 61, thread-a 60,
thread-b 53, mesh-hands 14). `data/beads.csv` is the cleaned table (one row
per bead: id, created/expires, lane, effective state, last recorded state,
artifact-ref flag, record length). `data/export_meta.json` records the
fetch. The grading data behind `analysis/agreement.py` is the Grading Corps
and Fish Jury receipt sets (13 corps jobs / 26 grades; 7 jury panels) —
receipt paths and parsing rules are in the script header.

## Findings

### 1. Where tasks die — survival analysis (`analysis/survival.py`)

287 of 336 beads had expired at export; 49 were still live (right-censored).
Of the expiries, the last recorded state was:

| State at expiry | Count | Share |
|---|---|---|
| UNDER_AUDIT (the grading queue) | 205 | **71.4%** |
| OPEN (never picked up) | 75 | 26.1% |
| IN_PROGRESS | 7 | 2.4% |

This **reproduces** the Bottleneck Radar probe's headline claim
(203/285 = 71.2%, Dec 29 snapshot) from the export itself — the export's own
number is **205/287 = 71.4%**. Beads that ever reached PASS_CLOSED: **0**.
Median Kaplan-Meier survival is 24.00 h, which is the dominant TTL, not a
completion time: expiry on this bus is TTL-driven, so the KM curve measures
how long work is *allowed* to live (steps at 0.08 h / 1 h / 24 h — the three
TTLs in use), and the state-at-expiry table measures where it was stuck when
the clock ran out. Log-rank, pre- vs post-Dec 24 cohorts: χ² = 0.036,
p = 0.85 — no survival difference; the TTL policy was uniform all week.

### 2. Do the graders agree? — inter-rater agreement (`analysis/agreement.py`)

- **Grading Corps** (13 jobs, 26 grades, families: anthropic, deepseek,
  local-qwen, z-ai): Fleiss' κ = **0.050** with all verdict categories,
  **0.259** on substantive verdicts only. Pairwise Cohen's κ (two-grader
  jobs) = **0.133**, raw agreement 38.5%. Job-level disagreement: 61.5%
  counting all grades, 40.0% among jobs with ≥2 substantive verdicts.
- **UNKNOWN is 38.5% of all corps grades** (10/26) — timeouts and
  unparseable rail output, counted as its own category throughout, never
  dropped. It is concentrated: the local-qwen (Loyal) family returned
  UNKNOWN on **5 of 5** grades (0 real verdicts), while deepseek carried
  8 PASS / 2 PARTIAL / 3 UNKNOWN of 13.
- **Fish Jury** (7 panels): Fleiss' κ = **0.351** on flag vs no-flag
  (voted votes only), 0.149 with abstention as a third category; 57.1% of
  panels had a split vote; outcomes 6 NO_ESCALATION / 1 ESCALATE. One jury
  receipt file (`jury-receipt-run4.json`) is not parseable JSON — it is
  counted and named in the output, not silently skipped.

### 3. Is the stream drifting? — cohort drift (`analysis/drift.py`)

First half vs second half of the record (split at the median creation time,
2026-12-26T20:50:41Z), using Population Stability Index and two-sample
Kolmogorov-Smirnov — the same instruments the companion MLOps flagship
applies to model data:

- **Observed lifetime:** PSI = 0.237 (moderate shift); KS D = 0.149,
  p = 0.048.
- **Record length** (evidence payload size): PSI = **0.681** (significant
  shift); KS D = 0.286, p ≈ 1.9×10⁻⁶; mean record length fell
  1454 → 1344 chars.
- **The operational drift:** the UNDER_AUDIT share of expiries **rose from
  65.3% (first half) to 80.0% (second half)**. The grading-queue death
  problem is not static — over this record it got worse.

## Reproduce

```bash
python3 analysis/survival.py     # also writes data/beads.csv
python3 analysis/agreement.py
python3 analysis/drift.py
python3 -m unittest discover -s tests -v   # estimator tests (hand-checked)
```

Outputs from the 2026-12-30 run are saved verbatim in `results/`.
Dependencies: Python 3 stdlib; `drift.py` uses scipy's KS test when
importable and falls back to a stdlib implementation of the same statistic.
Kaplan-Meier, log-rank, Fleiss' and Cohen's kappa, and PSI are implemented
from their definitions in the analysis modules (and unit-tested against
hand-computed examples in `tests/test_estimators.py`).

## Limitations, stated plainly

- **No per-bead transition timestamps exist on bead-bus v1.7.1.** Dwell time
  per state cannot be computed; all timing is creation-based, and an expired
  bead's event time is its TTL expiry, not a measured time-of-death. The
  state-at-expiry distribution is exact; durations are policy, not process.
- **Right-censoring** treats beads live at export as censored at export
  time (04:30:42Z); nothing is assumed about their eventual fate.
- **No free-text summary field** exists in the export; `summary_len` is the
  character length of each bead's canonical JSON record, used as a size
  proxy and labeled as such everywhere it appears.
- **Small samples for agreement:** 13 corps jobs and 7 jury panels. The
  kappas are exact for this record but carry wide uncertainty as estimates
  of the lanes' general behavior; the per-family tables are the more robust
  read at this n.
- The corps/jury receipts are read from their working directories (paths in
  `agreement.py`); the bead dataset is fully vendored under `data/`.

## Provenance

Staged locally 2026-12-29/30 as a Data Science flagship: the analyses were
written for this repo against the live export above. The dataset is
DreamNet's own operational record — no synthetic data anywhere in it.
