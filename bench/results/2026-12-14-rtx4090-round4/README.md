# Round 4: engine simulator, directly measured steps, same-machine validation

Qwen2.5-7B-Instruct on one RTX 4090, vLLM 0.34.0. This round measured single
engine steps directly, fitted the five-parameter engine cost model to them,
simulated 30 validation runs with it, committed those predictions, and only
then measured the 30 runs on the same machine. The criteria and the rules for
judging them below were committed before any measurement of this round
(commit 4bdaa5d).

## Pre-registered criteria

Written before the runs. The EngineCost form and parameters are not changed after the
validation runs are seen; any improvement would be a separate version marked
"post hoc", with both versions kept.

- S1: the five-parameter model's mean absolute residual over the measured grid points is at most 8%, and no point exceeds 20%.
- S2: over the 30 validation points, the mean absolute error of predicted against measured SLO goodput is at most 5%, and no point exceeds 15%.
- S3: at every point, the predicted share of successful requests over the TPOT SLO is within 15 percentage points of the measured share.
- S4: grouped by budget, predicted p99 TPOT is within 15% of measured.

## Judging rules

Fixed in `scripts/analyze4.py` before the runs:

- S1: residual = (fitted - measured) / measured step, over every measured grid
  point of `bench/step_cost.py`.
- S2: per run, error = (predicted - measured) / measured SLO goodput; mean of
  |error| over the 30 runs, and the largest.
- S3: per run, |predicted - measured| share, in percentage points, of
  successes with a TPOT that are over the 50 ms TPOT SLO.
- S4: runs grouped by token budget: a0 (2048), g-B-half (B*/2), g-B and j
  (B*), g-B-double (2B*). Per group, the mean over its runs of
  |predicted - measured| / measured p99 TPOT.

The predictions (`predictions/predictions.csv`) were committed in 1d8fa8b
at 2026-12-14T10:39:19Z and pushed at once; the validation driver started at
10:39:29Z (its process start time on the machine; `manifest.json`).

## Verdicts

| criterion | result | measured |
|---|---|---|
| S1 | **fail** | mean \|residual\| 7.1% over 54 grid points (within 8%), but 6 points over 20%, the largest -35.2% |
| S2 | **fail** | mean \|goodput error\| 8.9% over the 30 runs (limit 5%), largest -38.4% (a0, seed 21, 1.5C; limit 15%) |
| S3 | **fail** | 28 of 30 runs within 15 points; a0 seed 21 1.5C off by 23.0 points, g-B-double seed 24 1.2C by 16.3 |
| S4 | **pass** | mean \|p99 TPOT error\| per budget group: 2048 (a0) 7.3%, B/2 2.6%, B 3.1%, 2B 5.8% |

The model was not changed after the validation runs, and no post hoc version
was made.

## Step model, B* and validation

The same host as round 3 (same public address, EPYC 7B13, driver 580.105.08).

| | round 3 | round 4 |
|---|---|---|
| step_base | 15.32 ms | 15.32 ms |
| per decoding sequence | 0.0577 ms | 0.0569 ms |
| per prefill token | 0.0907 ms | 0.0911 ms |
| decode / prefill fit, mean abs. error | 4.2% / 5.2% | 3.7% / 4.1% (L = 128: -14.6%) |
| B* | 327 | **325** |
| validation on seed 114, p99 TPOT at 64 / 128 | 33.6 / 44.2 ms | 29.9 / 43.8 ms |
| corrected | no | no |

B*/2 = 162 is below 256, so g-B-half ran with `--max-num-seqs 162`; 2B* =
650.

## Direct step measurements

The engine sent one token per chunk: 16 requests of 64 tokens each arrived
in exactly 64 chunks (`bench/step_cost.py` checks this before measuring and
stops otherwise). Each point below is the median of 5 repeats of the longest
token gap after the injection (L > 0), or of the median gap over the last 20
tokens (L = 0), taken over the N decoding streams. C is the decoding
requests' prompt length. The engine log gave a KV cache of 111,616 tokens, so
N = 64 with C = 2048 and N = 128 with C = 512 or 2048 were skipped (over 80%
of it).

Measured step, ms:

| N | C | context tokens | L = 0 | L = 128 | L = 256 | L = 512 | L = 1024 | L = 1536 |
|---|---|---|---|---|---|---|---|---|
| 1 | 8 | 29 | 15.9 | 21.0 | 30.2 | 47.5 | 88.3 | 142.8 |
| 1 | 512 | 533 | 15.9 | 20.9 | 31.2 | 48.8 | 87.6 | 140.3 |
| 1 | 2048 | 2069 | 16.0 | 22.7 | 32.8 | 53.8 | 100.4 | 141.5 |
| 16 | 8 | 465 | 16.2 | 22.1 | 31.9 | 48.5 | 86.5 | 142.3 |
| 16 | 512 | 8553 | 16.8 | 23.4 | 32.9 | 55.1 | 96.4 | 137.6 |
| 16 | 2048 | 33225 | 18.1 | 28.3 | 37.9 | 50.8 | 93.0 | 147.4 |
| 64 | 8 | 1978 | 18.2 | 23.9 | 36.7 | 56.3 | 93.6 | 138.6 |
| 64 | 512 | 34593 | 20.3 | 30.7 | 42.9 | 60.5 | 108.7 | 156.6 |
| 128 | 8 | 4099 | 20.0 | 31.0 | 40.9 | 63.1 | 98.4 | 159.2 |

`engine_cost.json`, ordinary least squares over these 54 points:

| parameter | value |
|---|---|
| base_ns | 10.26 ms |
| ns_per_decoding_sequence | 35.1 µs |
| ns_per_decoding_sequence_squared | 0.356 µs |
| ns_per_prefill_token | 82.8 µs |
| ns_per_context_token | 0.184 µs |

Residual, (fitted - measured) / measured:

| N | C | L = 0 | L = 128 | L = 256 | L = 512 | L = 1024 | L = 1536 |
|---|---|---|---|---|---|---|---|
| 1 | 8 | -35.2% | -0.4% | +4.2% | +10.9% | +7.7% | -3.7% |
| 1 | 512 | -34.7% | +0.6% | +1.2% | +8.2% | +8.6% | -2.0% |
| 1 | 2048 | -33.2% | -6.3% | -2.9% | -1.3% | -4.9% | -2.6% |
| 16 | 8 | -32.0% | -2.1% | +0.8% | +10.1% | +10.7% | -2.9% |
| 16 | 512 | -25.8% | -1.4% | +2.3% | -0.4% | +0.9% | +1.5% |
| 16 | 2048 | -5.9% | -2.5% | +0.8% | +16.9% | +9.5% | -2.2% |
| 64 | 8 | -21.4% | +4.4% | -3.3% | +0.7% | +5.9% | +2.1% |
| 64 | 512 | +0.1% | +0.9% | -3.3% | +3.7% | -3.3% | -5.8% |
| 128 | 8 | +6.6% | +3.1% | +3.8% | +0.9% | +7.9% | -6.7% |


**The residuals have structure**, and the model's five terms cannot follow
it:

- **Pure decode steps sit above the line.** Every L = 0 point with N up to 64
  is underestimated by 21-35%: a decode-only step takes about 16 ms at small
  N, but the fit's base is 10.3 ms, because adding 128 prompt tokens costs
  only about 5 ms more, not the 11.6 ms the prefill slope implies. The step
  cost jumps between L = 0 and L > 0 and then grows more slowly at small L.
- **Prefill is not linear.** L = 512 and 1024 are mostly overestimated (up
  to +17%), L = 1536 mostly underestimated (to -7%).
- **N² is fitted on N <= 128 only.** On the same machine, `step_model.json`
  measured pure decode at N = 192 and 256 (8-token prompts, 300 output
  tokens): 25.2 and 31.5 ms. The fitted model gives 35.7 and 50.0 ms there
  (+42%, +59%), and 10-12 ms against about 16-17 ms for N = 1-32 (-29 to
  -35%). The validation runs reach N = 256 and 57,000 context tokens on seed
  21 (simulated), beyond the grid in both N and context.
- **Repeats vary.** Over the 5 repeats of a point, max - min is a median 11%
  of the point's value and up to 40% (N = 16, C = 2048, L = 512: 42-62 ms),
  so part of the residual at single points is measurement noise.

No term was added to absorb this.

## Validation: predictions against measurements

Seeds 21, 24, 52 at 1.2C and 1.5C (C = 15, 12, 26 req/s), TTFT SLO 2 s, TPOT
SLO 50 ms. Every measured run used the same workload file as its prediction
(SHA256 checked).

| config | seed | x C | goodput pred / meas | error | SLO share pred / meas | over-TPOT pred / meas | p50 TPOT pred / meas | p99 TPOT pred / meas | p99 error |
|---|---|---|---|---|---|---|---|---|---|
| a0 | 21 | 1.2 | 18.00 / 18.00 | +0.0% | 100.0% / 100.0% | 0.0% / 0.0% | 27.1 / 29.1 | 33.4 / 31.5 | +6.1% |
| g-B-half | 21 | 1.2 | 17.79 / 17.10 | +4.0% | 98.8% / 95.0% | 0.0% / 0.0% | 25.3 / 26.1 | 25.6 / 27.0 | -5.1% |
| g-B | 21 | 1.2 | 18.00 / 18.00 | +0.0% | 100.0% / 100.0% | 0.0% / 0.0% | 27.2 / 30.1 | 33.4 / 36.3 | -8.0% |
| g-B-double | 21 | 1.2 | 18.00 / 18.00 | +0.0% | 100.0% / 100.0% | 0.0% / 0.0% | 27.1 / 29.5 | 33.5 / 32.6 | +2.6% |
| j | 21 | 1.2 | 18.00 / 18.00 | +0.0% | 100.0% / 100.0% | 0.0% / 0.0% | 27.2 / 30.0 | 33.4 / 36.5 | -8.5% |
| a0 | 21 | 1.5 | 8.78 / 14.25 | -38.4% | 39.0% / 63.3% | 59.6% / 36.6% | 56.3 / 46.4 | 77.8 / 67.8 | +14.7% |
| g-B-half | 21 | 1.5 | 17.94 / 15.65 | +14.6% | 79.7% / 69.6% | 0.0% / 0.0% | 25.0 / 25.3 | 25.4 / 26.5 | -4.1% |
| g-B | 21 | 1.5 | 21.27 / 19.70 | +8.0% | 94.5% / 87.6% | 0.0% / 0.0% | 43.6 / 44.6 | 45.9 / 47.2 | -2.8% |
| g-B-double | 21 | 1.5 | 8.78 / 10.36 | -15.3% | 39.0% / 46.0% | 59.6% / 52.5% | 55.9 / 51.9 | 77.9 / 72.7 | +7.1% |
| j | 21 | 1.5 | 21.51 / 20.83 | +3.2% | 95.6% / 92.6% | 0.0% / 0.0% | 43.8 / 46.2 | 45.9 / 47.3 | -2.9% |
| a0 | 24 | 1.2 | 10.63 / 8.88 | +19.6% | 73.8% / 61.7% | 26.2% / 38.3% | 32.1 / 41.5 | 89.2 / 100.5 | -11.2% |
| g-B-half | 24 | 1.2 | 11.86 / 12.10 | -2.0% | 82.3% / 84.0% | 0.0% / 0.0% | 24.3 / 23.1 | 24.7 / 24.5 | +0.7% |
| g-B | 24 | 1.2 | 13.99 / 13.54 | +3.4% | 97.2% / 94.0% | 0.0% / 0.0% | 38.5 / 37.1 | 39.5 / 39.8 | -0.9% |
| g-B-double | 24 | 1.2 | 10.45 / 8.10 | +29.1% | 72.6% / 56.2% | 27.4% / 43.8% | 34.9 / 43.8 | 67.7 / 73.4 | -7.7% |
| j | 24 | 1.2 | 14.17 / 14.11 | +0.4% | 98.4% / 98.0% | 0.0% / 0.0% | 38.3 / 37.2 | 39.8 / 40.5 | -1.6% |
| a0 | 24 | 1.5 | 5.30 / 4.84 | +9.6% | 29.4% / 26.9% | 70.4% / 70.4% | 96.9 / 89.7 | 196.2 / 201.2 | -2.5% |
| g-B-half | 24 | 1.5 | 10.88 / 9.96 | +9.3% | 60.4% / 55.3% | 0.0% / 0.0% | 24.3 / 22.6 | 24.8 / 24.3 | +2.3% |
| g-B | 24 | 1.5 | 14.96 / 13.55 | +10.4% | 83.1% / 75.3% | 0.0% / 0.0% | 38.3 / 38.4 | 38.9 / 39.9 | -2.5% |
| g-B-double | 24 | 1.5 | 5.57 / 4.27 | +30.4% | 30.9% / 23.7% | 66.1% / 70.6% | 66.5 / 69.0 | 67.9 / 71.9 | -5.6% |
| j | 24 | 1.5 | 16.42 / 16.31 | +0.6% | 91.2% / 90.6% | 0.0% / 0.0% | 38.6 / 38.5 | 39.1 / 39.7 | -1.6% |
| a0 | 52 | 1.2 | 21.81 / 19.03 | +14.6% | 69.9% / 61.0% | 30.1% / 39.0% | 33.1 / 42.0 | 110.7 / 103.6 | +6.9% |
| g-B-half | 52 | 1.2 | 25.49 / 26.16 | -2.6% | 81.7% / 83.8% | 0.0% / 0.0% | 23.7 / 21.7 | 24.4 / 23.8 | +2.6% |
| g-B | 52 | 1.2 | 31.20 / 31.20 | +0.0% | 100.0% / 100.0% | 0.0% / 0.0% | 37.2 / 36.2 | 37.9 / 38.6 | -1.8% |
| g-B-double | 52 | 1.2 | 20.58 / 19.45 | +5.8% | 66.0% / 62.3% | 34.0% / 37.7% | 33.2 / 41.9 | 64.8 / 68.3 | -5.2% |
| j | 52 | 1.2 | 31.20 / 31.20 | +0.0% | 100.0% / 100.0% | 0.0% / 0.0% | 37.2 / 36.1 | 37.9 / 38.3 | -1.2% |
| a0 | 52 | 1.5 | 13.70 / 12.12 | +13.0% | 35.1% / 31.1% | 64.9% / 68.9% | 91.7 / 100.5 | 181.3 / 186.2 | -2.6% |
| g-B-half | 52 | 1.5 | 22.31 / 22.25 | +0.3% | 57.2% / 57.0% | 0.0% / 0.0% | 23.9 / 22.8 | 24.4 / 24.2 | +0.9% |
| g-B | 52 | 1.5 | 32.41 / 29.80 | +8.7% | 83.1% / 76.4% | 0.0% / 0.0% | 37.4 / 37.2 | 37.9 / 39.0 | -2.9% |
| g-B-double | 52 | 1.5 | 10.93 / 8.91 | +22.7% | 28.0% / 22.8% | 72.0% / 77.2% | 64.7 / 67.0 | 64.8 / 69.2 | -6.3% |
| j | 52 | 1.5 | 36.43 / 36.20 | +0.6% | 93.4% / 92.8% | 0.0% / 0.0% | 37.4 / 37.2 | 37.9 / 39.0 | -2.7% |

Per configuration, goodput error (predicted - measured) / measured:

| config | budget | mean \|error\| | largest \|error\| | mean signed error | runs over 15 TPOT points |
|---|---|---|---|---|---|
| a0 | 2048 | 15.9% | 38.4% | +3.1% | 1 |
| g-B-half | 162 | 5.4% | 14.6% | +3.9% | 0 |
| g-B | 325 | 5.1% | 10.4% | +5.1% | 0 |
| g-B-double | 650 | 17.2% | 30.4% | +12.1% | 1 |
| j | 325 | 0.8% | 3.2% | +0.8% | 0 |

Where it is right and where it is wrong:

- **Points that meet every SLO** (all configurations at seed 21, 1.2C except
  g-B-half, and the B* ones on seed 52 at 1.2C) are predicted exactly; they
  say nothing about the cost model.
- **j is predicted within 3.2% everywhere.** Its admission keeps the engine
  near B* with few requests waiting, a regime the grid covers.
- **g-B and g-B-half under overload are mostly predicted too high**: at
  1.5C g-B by 8.0-10.4%, g-B-half by 0.3-14.6%. The simulation gives fewer
  first tokens aborted at 2 s than were measured. TPOT is right (p99 within
  5%); the miss is in TTFT. Steps with
  little prefill are underestimated (the L = 0 structure above), which makes
  prefill queues drain faster in the simulation; whether that is the whole
  cause was not tested.
- **a0 and g-B-double, whose steps hold many prompt tokens and up to 256
  decoding requests, are off by up to 38%, in both directions.** Their
  goodput depends on how many successes cross the 50 ms TPOT line, a share
  the model misses by up to 23 points. On seed 21 at 1.5C it predicts 59.6%
  over the line against 36.6% measured, consistent with the N² term making
  large decode batches too slow.
- **p99 TPOT is predicted well** (S4): within 15% at every run, within 9%
  everywhere except a0 seed 21 at 1.5C (+14.7%) and a0 seed 24 at 1.2C
  (-11.2%).

## History: rounds 2 and 3 with their own linear step model

No pass criteria. Each round's `step_model.json` as an EngineCost (base, per
decoding sequence, per prefill token; no squared or context term, no
correction), every main run simulated and compared with what was measured.
Mean over all main runs, and over the runs at 1.2C and above only (below
1.2C most runs meet every SLO and are predicted exactly).

| round | config | runs | mean \|goodput error\| | at >= 1.2C | largest | mean \|p99 TPOT error\| |
|---|---|---|---|---|---|---|
| 2 | a0 | 9 | 29.5% | 38.0% | 163.4% | 17.8% |
| 2 | b2-t5000 | 9 | 12.6% | 11.8% | 31.6% | 15.8% |
| 2 | g-B | 9 | 8.5% | 12.0% | 31.3% | 11.2% |
| 2 | g-B-double | 4 | 20.5% | 20.5% | 26.6% | 2.9% |
| 2 | g-B-half | 4 | 26.9% | 26.9% | 29.0% | 21.0% |
| 2 | h-t12000 | 9 | 6.3% | 9.1% | 31.3% | 10.4% |
| 2 | h-t16000 | 9 | 8.6% | 12.3% | 31.1% | 11.1% |
| 2 | h-t2000 | 9 | 4.3% | 6.0% | 13.6% | 12.1% |
| 2 | h-t20000 | 9 | 9.1% | 12.9% | 32.7% | 11.1% |
| 2 | h-t4000 | 9 | 5.1% | 6.7% | 13.2% | 11.1% |
| 2 | h-t8000 | 9 | 5.8% | 8.2% | 27.3% | 10.4% |
| 2 | i | 9 | 6.8% | 9.9% | 30.5% | 11.1% |
| 3 | a0 | 21 | 8.6% | 21.7% | 79.8% | 16.4% |
| 3 | g-B | 18 | 6.4% | 9.2% | 21.2% | 12.6% |
| 3 | h-t12000 | 18 | 3.8% | 5.5% | 15.3% | 11.1% |
| 3 | h-t4000 | 6 | 2.9% | 4.3% | 10.4% | 15.3% |
| 3 | i | 10 | 4.8% | 6.0% | 17.5% | 13.4% |
| 3 | j | 18 | 3.4% | 4.8% | 9.2% | 12.5% |

The linear model is close near B* with admission (h, i, j: 4-13% at 1.2C and
above) and far off at the default budget (round 2 a0 30% over all runs, 38%
at 1.2C and above, with one run at +163%) and at B*/2 and 2B* (21-27%, all
underestimated). The five-parameter model of this round, on other runs, did
better at B*/2 (5.4% against 26.9% for round 2's history) and slightly better
at 2B* (17.2% against 20.5%), and is still far off at the default budget
(15.9%). These compare different runs on different machines, so they are
indications, not a controlled comparison.

## vLLM's max_num_queued_tokens

The simulator follows vLLM 0.34.0's own check, which differs from "unprefilled
prompt tokens plus the new request exceed the limit": `check_admission`
rejects when `get_num_queued_tokens() >= max_num_queued_tokens`, without the
new request's length, and `get_num_queued_tokens` sums the whole
`prompt_len` of every request still prefilling, however much of it is done,
until its first output reaches the API server. `engine-checks/` has the
excerpt from the installed package; it is identical to the v0.34.0 tag. No
validation run used this limit.

## What is unreliable or unexplained

- **The grid does not cover the runs.** It stops at N = 128 and about 35,000
  context tokens; the simulated validation runs reach N = 256 and 57,000. The
  N² term carries the fit out there badly (+59% at N = 256 against an
  independent measurement).
- **The g-B overestimate at 1.5C** (8-15% too high, too few TTFT aborts) is
  not explained beyond the L = 0 structure.
- **Single runs.** Each validation point ran once. Round 3 measured a0 at
  seed 21, 1.5C on this same host at 12.52 req/s; this round measured 14.25.
  A run-to-run spread of that size at the default budget is larger than some
  of the errors judged here.
- **The KV cache size differed between engine starts**: 111,616 tokens in the
  first start (used for skipping grid points) and 118,784 in later starts.
  Both give the same skipped points.
- **The simulator leaves out** KV cache limits and preemption (none
  happened in the runs), network and worker overheads, and the time vLLM
  takes to abort a request after the client leaves; it gives a request up at
  its deadline exactly.

## Files

| path | contents |
|---|---|
| `manifest.json` | machine, software, B*, engine groups, run times |
| `step-model/` | `step_model.json` and its fits |
| `validate-b325/` | validation on seed 114 and the phase 1 log |
| `step-cost/step_cost.json` | every grid point with its 5 repeats and context tokens, and the skipped points |
| `engine-cost/engine_cost.json` | the five parameters and every point's residual |
| `predictions/` | `predictions.csv`, the simulated rows and request timings, committed before the runs |
| `runs/` | the 30 measured runs: one CSV per configuration and window, request timings, engine `/metrics` before and after, j's prediction logs |
| `analysis/` | `comparison.csv` and `tables.md`, predictions against measurements |
| `history/` | rounds 2 and 3 simulated with their linear step models |
| `engine-checks/` | vLLM's `max_num_queued_tokens` check as installed |
| `engine-logs/` | vLLM logs, gzipped |
| `scripts/` | `round4.py` (driver), `predict4.py`, `history4.py`, `analyze4.py`, `common4.py`, `start_engine.sh` |
| `round4.log` | the driver's output |

Workload files are left out; the scripts rebuild them byte for byte from
`data/BurstGPT_1.csv`, the seeds and the rates, and check their SHA256.
