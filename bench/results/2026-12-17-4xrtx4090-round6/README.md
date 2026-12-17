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

## Results

Not run yet.
