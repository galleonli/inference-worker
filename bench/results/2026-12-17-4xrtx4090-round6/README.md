# Round 6: when the router does not see all the load

In round 5b, with fresh load views, round_robin came within 2.3% of the
load-aware strategies: when all traffic passes one router and the replicas
are identical, taking replicas in turn is enough. This round sends part of
the traffic around the router, straight to replica 0, and asks two
questions. Do the load-aware strategies notice that replica 0 is busier and
send it less? And how much does `local_count` get, which never polls and
only counts the router's own requests in flight?

## Setup

- Four RTX 4090s in one machine, one vLLM 0.34.0 engine per GPU
  (`vllm/vllm-openai:v0.34.0`, Qwen2.5-7B-Instruct), each with its own
  token-budget worker with calibration. The router runs in the replay
  client, as in round 5b.
- Phase 1, on GPU 0 alone: `step_model.json` from an engine with default
  flags, B* from it, and B* validated on seed 114 (p99 TPOT at 128
  concurrent requests within 50 ms; otherwise B* = floor(B* * 45 / p99)
  and one more validation). All four engines then run
  `--max-num-batched-tokens B*` and every worker `--tokens-per-step B*`.
- Windows: seeds 21, 24 and 52, 2400 s BurstGPT windows built as in round
  5b, at 114, 62.4 and 83.2 req/s over the four replicas (round 5b's 1.2x).
  TTFT SLO 2 s, TPOT SLO 50 ms.
- Bypass: only requests arriving from 25% up to 75% of the window can be
  bypassed. In arrival order each of them draws once from
  `random.Random(42)` and, if the draw is below 0.2, goes to replica 0
  without passing the router, which never learns of it. Every strategy
  replays the same bypassed requests (`bench/multi/replay.py`, `--bypass`).
- Strategies: `round_robin`, `local_count`, `least_pending` and
  `predicted_wait`. All but `local_count` use seq accounting and 50 ms polls
  unless noted; `local_count` never polls. The router's seed is 0.

The 30 runs, in the order they are measured, window by window:

| group | strategies | runs |
|---|---|---|
| no bypass | round_robin, local_count, least_pending (50 ms, seq), predicted_wait (50 ms, seq) | 12 |
| 20% bypass | the same four | 12 |
| 20% bypass, poll interval | least_pending at 1 s and 5 s (seq) | 6 |

`scripts/common6.py` lists them, `scripts/round6.py` runs them, and
`scripts/predict6.py` simulates them with `bench/sim/routed.py` on round
4's `engine_cost.json` and this round's step model and B*. The predictions
are committed before the first formal run.

## Pre-registered criteria

Written before any GPU measurement of this round. They are not changed
after the results are seen.

- Q1: without bypass, the four strategies' overall SLO goodput differs by at most 3% in every window.
- Q2: with 20% bypass, least_pending at 50 ms polls reaches a bypassed-request SLO rate at least 10 percentage points above round_robin, in at least two windows.
- Q3: with 20% bypass, least_pending at 50 ms polls has overall SLO goodput no lower than round_robin, in all three windows.
- Q4: with 20% bypass, least_pending at 50 ms polls reaches a bypassed-request SLO rate at least 5 percentage points above local_count, in at least two windows.
- Q5: the simulator's predicted overall SLO goodput has a mean error of at most 5% over all runs, and at most 10% at any run.

## Judging rules

Fixed in `scripts/analyze6.py` before the runs:

- Overall SLO goodput is the number of requests per second of the window
  that succeeded with TTFT at most 2 s and TPOT at most 50 ms.
- An SLO rate is the share of a group of requests that did so; a rejected
  request did not. Bypassed requests are those sent straight to replica 0.
- Every point has one run. "least_pending at 50 ms polls" is least_pending
  with seq accounting and 50 ms polls.
- Q1: in each window, (max - min) / min of the four strategies' overall SLO
  goodput without bypass.
- Q2 and Q4: the bypassed SLO rate of least_pending at 50 ms minus that of
  round_robin (Q2) or local_count (Q4), in percentage points.
- Q3: overall SLO goodput of least_pending at 50 ms minus that of
  round_robin, at least 0.
- Q5: per run, error = (predicted - measured) / measured overall SLO
  goodput; the mean of |error| over all 30 runs, and the largest.
- Every run records the p50 and p99 send lateness; runs where either is
  over 5 ms are listed apart.

## Verdicts

| criterion | result | measured |
|---|---|---|
| Q1 | **pass** | (max - min) / min of the four strategies without bypass: seed 21 1.7%, seed 24 0.2%, seed 52 0.0% |
| Q2 | **pass** | bypassed SLO rate, least_pending at 50 ms minus round_robin: +33.0, +15.1 and +12.4 pp (seeds 21, 24, 52), all three over 10 |
| Q3 | **pass** | overall SLO goodput, least_pending at 50 ms minus round_robin: +1.89, +1.27 and +1.92 req/s |
| Q4 | **pass** | bypassed SLO rate, least_pending at 50 ms minus local_count: +29.0, +9.6 and +0.0 pp; two windows over 5 |
| Q5 | **pass** | mean \|goodput error\| 1.5% over the 30 runs (limit 5%); largest +4.7% (seed 21, predicted_wait, no bypass), limit 10% |

Judged on the predictions alone, Q1 to Q4 also all pass, with the same
windows deciding Q2 and Q4. No run had a p50 or p99 send lateness over
5 ms (largest p99 2.97 ms) and no poll timed out. The configuration was not
changed and nothing was rerun after the results were seen.
`analysis/verdicts.md` is `scripts/analyze6.py`'s own output,
`analysis/tables.md` has every run, and `analysis/runs.csv` every field.

## Step model, B* and validation

| | round 5b | round 6 (GPU 0) |
|---|---|---|
| CPU | AMD Eng Sample 100-000000894-04, 192 logical CPUs | AMD EPYC 9554, 256 logical CPUs |
| step_base | 15.21 ms | 15.34 ms |
| per decoding sequence | 0.0602 ms | 0.0554 ms |
| per prefill token | 0.0933 ms | 0.0894 ms |
| decode / prefill fit, mean abs. error | 4.6% / 4.5% | 3.5% / 4.2% (L = 128: -14.2%) |
| B* | 319 | **331** |
| validation on seed 114, p99 TPOT at 64 / 128 | 30.8 / 44.4 ms | 30.1 / 43.5 ms |
| corrected | no | no |

43.5 ms at 128 concurrent requests is within 50 ms, so B* stayed at 331.
All four engines ran `--max-num-batched-tokens 331` with the default
`--max-num-seqs` 256, and every worker `--tokens-per-step 331`.

## Results

Overall goodput is SLO goodput in req/s over the four replicas; the
simulator's prediction is in brackets. The bypass picked 731, 385 and 378
requests in seeds 21, 24 and 52, 9.6%, 9.0% and 11.5% of each window's
requests.

Without bypass:

| window | round_robin | local_count | least_pending | predicted_wait |
|---|---|---|---|---|
| 21 | 101.02 (104.35) | 100.22 (104.02) | 100.76 (104.50) | 99.31 (104.02) |
| 24 | 61.14 (61.76) | 61.10 (61.57) | 61.17 (61.80) | 61.23 (61.67) |
| 52 | 83.20 (83.20) | 83.20 (83.20) | 83.20 (83.20) | 83.20 (83.20) |

With 20% bypass, overall goodput, then the SLO rate of the bypassed and of
the routed requests:

| window | strategy | goodput | bypassed SLO rate | routed SLO rate | requests to replica 0 | rejected by replica 0 |
|---|---|---|---|---|---|---|
| 21 | round_robin | 98.86 (102.64) | 49.5% (52.1%) | 90.7% | 2450 | 674 |
| 21 | local_count | 99.11 (102.11) | 53.5% (60.1%) | 90.5% | 2480 | 741 |
| 21 | least_pending, 50 ms | 100.75 (104.30) | 82.5% (85.2%) | 89.0% | 1914 | 188 |
| 21 | predicted_wait, 50 ms | 99.59 (103.97) | 71.8% (76.7%) | 89.0% | 2142 | 422 |
| 21 | least_pending, 1 s | 100.25 (104.32) | 65.3% (76.5%) | 90.4% | 2217 | 479 |
| 21 | least_pending, 5 s | 99.17 (102.67) | 53.9% (65.8%) | 90.5% | 2450 | 697 |
| 24 | round_robin | 59.92 (59.92) | 79.0% (77.4%) | 97.7% | 1357 | 170 |
| 24 | local_count | 60.25 (60.47) | 84.4% (87.0%) | 97.8% | 1263 | 147 |
| 24 | least_pending, 50 ms | 61.19 (61.71) | 94.0% (94.8%) | 98.5% | 1164 | 37 |
| 24 | predicted_wait, 50 ms | 61.32 (61.68) | 93.8% (94.8%) | 98.7% | 1178 | 44 |
| 24 | least_pending, 1 s | 60.91 (61.22) | 88.8% (94.0%) | 98.5% | 1206 | 102 |
| 24 | least_pending, 5 s | 60.63 (61.13) | 87.5% (90.9%) | 98.1% | 1195 | 119 |
| 52 | round_robin | 81.28 (80.97) | 87.6% (87.0%) | 99.0% | 1105 | 76 |
| 52 | local_count | 83.20 (83.20) | 100.0% (100.0%) | 100.0% | 922 | 0 |
| 52 | least_pending, 50 ms | 83.20 (83.20) | 100.0% (100.0%) | 100.0% | 873 | 0 |
| 52 | predicted_wait, 50 ms | 83.20 (83.20) | 100.0% (100.0%) | 100.0% | 913 | 0 |
| 52 | least_pending, 1 s | 83.20 (83.20) | 100.0% (100.0%) | 100.0% | 887 | 0 |
| 52 | least_pending, 5 s | 83.20 (83.20) | 100.0% (100.0%) | 100.0% | 889 | 0 |

The routed SLO rate is the same for every strategy within 1.7 points. What
the strategies change is how the bypassed requests fare: round_robin keeps
sending replica 0 its full quarter on top of the bypass, so replica 0
receives 731, 386 and 378 more requests than each other replica (seeds 21,
24, 52); in seed 21 it rejected 674, against 50 to 73 on each of the
others. least_pending at 50 ms sees replica 0's pending prompt tokens grow
and sends it less, and its bypassed requests met their SLOs 12 to 33 points
more often. local_count only sees replica 0 through its own requests there
ending later. In seed 21 that did not help at all: it sent replica 0 30
more requests than round_robin did. In seed 24 it sent 94 fewer, and in
seed 52 183 fewer, which was enough there for every request to meet its
SLOs. Older load views lose
most of least_pending's advantage: in seed 21 the bypassed SLO rate fell
from 82.5% at 50 ms to 65.3% at 1 s and 53.9% at 5 s, close to
round_robin's 49.5%.

The router's polling, with seq accounting, every run:

| poll interval | GetWorkerState calls per second | p50 / p99 call time |
|---|---|---|
| 50 ms | 60.3 to 62.3 (seed 21), 70.2 to 71.8 (seeds 24, 52) | 1.99 to 2.25 / 14.9 to 16.3 ms (seed 21); 1.30 to 1.64 / 2.45 to 3.96 ms (seeds 24, 52) |
| 1 s | 3.9 to 4.0 | 1.42 to 2.36 / 2.85 to 16.12 ms |
| 5 s | 0.8 | 1.52 to 2.44 / 2.20 to 14.48 ms |

Four replicas polled every 50 ms would be 80 calls per second; the polling
thread waits the interval after each round of four calls, and the round
itself takes several milliseconds, so the measured rate is lower, and
lowest in seed 21, where the workers answer slowest. local_count made no
calls.

## Predictions against measurements

The simulator's overall goodput was within 1.5% on average (Q5), but it
was optimistic in every seed 21 run, by 3.0% to 4.7%. For the bypassed
requests it was within 5 points for every strategy polled every 50 ms,
6.6 points too optimistic for local_count in seed 21, and too optimistic
with older views: least_pending at 1 s and 5 s was predicted
11.2 and 11.9 points better than measured in seed 21, 5.2 and 3.4 points
in seed 24. The simulator has no delay between a poll and its snapshot or
between a send and its admission, so it overstates how much a 1 s or 5 s
old view, combined with the router's own sends, still shows.

## What is not reliable or not explained

- Every point is one run. Round 5b's three runs of the same point differed
  by up to 1.2% in goodput (seed 21, round_robin, 1.5x), so Q3's margins of
  1.3 to 1.9 req/s (1.9% to 2.4%) are only a little above that, and the
  1.7% spread of seed 21 in Q1 is of the same order.
- Seed 52 is not loaded enough to separate the load-aware strategies: with
  bypass, local_count, least_pending and predicted_wait all met every SLO,
  so Q4's +0.0 there says nothing about the two strategies. Q4 rests on
  seeds 21 and 24.
- predicted_wait at 50 ms handled the bypass worse than least_pending in
  seed 21 (71.8% against 82.5% of bypassed requests; 2142 against 1914
  requests to replica 0). The simulator predicted the same gap (76.7%
  against 85.2%). The cause was not investigated.
- local_count spread requests unevenly without bypass (seed 24: 1039,
  1190, 1127 and 914), as it counts a long request the same as a short
  one. This did not change goodput measurably.
- The machine is not the one round 5b used: that offer was gone, and this
  round used a retail EPYC 9554 of the same generation instead of an
  engineering sample. B* came out 331 instead of 319, so absolute goodput
  is not directly comparable with round 5b's.
- After the last run ended, the instance stayed up for 23 minutes because
  the progress check mistook itself for the still-running driver. This
  cost about 0.75 dollars and touched no result.
