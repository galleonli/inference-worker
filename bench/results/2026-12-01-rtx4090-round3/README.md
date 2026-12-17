# Round 3: online calibration, capacity sweep, prediction log

Qwen2.5-7B-Instruct on one RTX 4090, vLLM 0.34.0. Third and last round. The
code under test is the token-budget policy from round 2 with online
calibration of its predicted first-token waits (configuration `j`), next to
the uncalibrated policy (`i`), the default engine (`a0`), the engine with the
token budget B* alone (`g-B`), and B* with vLLM's own queued-token limit
(`h-t4000`, `h-t12000`).

## Pre-registered criteria

Written before the runs. The four calibration
constants (64, 16, 0.9, one half) were not tuned on these windows.

- K1: in every window and at every rate, j reaches at least 97% of h-t12000's goodput, and on seed 21 also at least 97% of h-t4000's. Judged once by requests and once by tokens.
- K2: at the four points of seeds 24 and 52 at 1.2C and 1.5C, j reaches at least 98% of i.
- K3: on seed 21 at 1.5C, j is at least 5% above i. Predicted 18.5 to 19.5 req/s.
- K4: in every run of j, accepted requests without a first token by their deadline are at most 10% of accepted requests.

Judging rules fixed in `scripts/analyze3.py` before any data: the repeated
point (seed 21 at 1.5C) is judged on the mean of its three runs, and each run
is listed too; K2 uses request goodput; an "accepted late" request in K4 is a
prediction-log row with no first output, or one after its budget.

## Verdicts

| criterion | result | measured |
|---|---|---|
| K1 | **pass** | j / h-t12000 between 0.994 and 1.082 at every point, by requests and by tokens; on seed 21, j / h-t4000 between 1.000 and 1.023 by requests, 1.000 and 1.022 by tokens |
| K2 | **pass** | j / i = 1.006 and 0.998 on seed 24 (1.2C, 1.5C), 1.000 and 1.000 on seed 52 |
| K3 | **pass** on the ratio; the predicted value **missed** | seed 21 at 1.5C, mean of three runs: j 20.64, i 19.26 req/s, j / i = 1.072. j is above the predicted 18.5-19.5 |
| K4 | **pass** | accepted but late in j runs: at most 0.5% (8 of 1552, seed 21 at 1.4C) |

The K3 prediction was made from round 2's machine, where `i` reached 16.79
req/s at this point. On this machine `i` already reaches 19.26 and `g-B`
19.41, so the absolute range did not carry over; the ratio did.

## The main gain comes from the engine parameters

As in round 2, most of the improvement over the default engine comes from
setting vLLM's `--max-num-batched-tokens` to the budget B* that the step
model gives, so that no step stalls the decoding requests. That idea is
Sarathi-Serve's (Agrawal et al., "Taming Throughput-Latency Tradeoff in LLM
Inference with Sarathi-Serve", OSDI 2024). At 1.5C:

| window | a0 | g-B (B* only) | a0 → g-B | j | g-B → j | best h at that point | j / best h |
|---|---|---|---|---|---|---|---|
| 21 | 12.52 | 19.41 | +55% | 20.64 (mean of 3) | +6% | 20.18 (h-t4000, mean of 3) | 1.023 |
| 24 | 4.60 | 13.09 | ×2.8 | 16.24 | +24% | 15.81 (h-t12000) | 1.027 |
| 52 | 12.09 | 29.29 | ×2.4 | 36.01 | +23% | 35.66 (h-t12000) | 1.010 |

On top of B*, admission matters once the load is above what the engine can
finish in time: `g-B` admits everything and loses the excess as first tokens
aborted at 2 s. vLLM's own `--max-num-queued-tokens` (h) and the worker
policies (i, j) both recover most of that, and they end within a few percent
of each other. Calibration (j against i) adds 7% on seed 21 at 1.5C and
nothing on seeds 24 and 52 (see "Prediction log" for why).

**j against h, both ways of counting.** Taking the best queued-token limit
at each point, j is 0.994 to 1.027 of it (0.994 only on seed 21 at 1.3C).
Taking one limit fixed for all points, j is 0.994 to 1.082 of h-t12000 (the
1.082 is seed 21 at 1.5C, where one h-t12000 repeat fell to 18.34; without it
1.062), and 1.000 to 1.023 of h-t4000 on seed 21, the only window where
h-t4000 ran. The best limit is not the same everywhere: h-t4000 is ahead on seed 21 at 1.4C
and 1.5C, h-t12000 at 1.3C. j needs no limit chosen per window, but its edge
over a well-chosen limit is 0-3%, within what a single run varies at some
points (h-t12000 moved by 1.2 req/s between repeats, below).

## Capacity

Highest rate up to which every rate run meets the SLO share; the grid is
0.1C from 1.0C to 1.5C, and for a0 0.6C to 1.0C, 1.2C and 1.5C. "1.5C" is the
top of the grid, so it means at least 1.5C. "1.2C" for a0 means somewhere in
[1.2C, 1.5C). i ran only 1.2C and 1.5C on seeds 24 and 52.

| window | config | 99% | 90% |
|---|---|---|---|
| 21 | a0 | 1.2C | 1.2C |
| 21 | g-B | 1.3C | 1.4C |
| 21 | h-t4000 | 1.2C | 1.5C |
| 21 | h-t12000 | 1.3C | 1.4C |
| 21 | i | 1.3C | 1.4C |
| 21 | j | 1.3C | 1.5C |
| 24 | a0 | 0.8C | 0.9C |
| 24 | g-B | 1.1C | 1.2C |
| 24 | h-t12000 | 1.1C | 1.4C |
| 24 | i | <1.2C | 1.5C |
| 24 | j | 1.1C | 1.5C |
| 52 | a0 | 0.6C | 1.0C |
| 52 | g-B | 1.3C | 1.3C |
| 52 | h-t12000 | 1.2C | 1.5C |
| 52 | i | 1.2C | 1.5C |
| 52 | j | 1.3C | 1.5C |

At the 99% threshold the engine budget does all the work: g-B and j have the
same capacity on every window. At 90%, admission adds one to three grid steps
on top of g-B, and j reaches the top of the grid on all three windows.

## Goodput at every point

Single runs, except seed 21 at 1.5C, where the table shows the first run and
the repeats are below. Per-run status counts, TTFT and TPOT percentiles,
TPOT misses and the engine's waiting queue are in `analysis/tables.md`.

**Window seed 21** (C = 15 req/s), goodput in requests/s, SLO share in brackets

| config | 0.6C | 0.7C | 0.8C | 0.9C | 1.0C | 1.1C | 1.2C | 1.3C | 1.4C | 1.5C |
|---|---|---|---|---|---|---|---|---|---|---|
| a0 | 9.00 (100.0%) | 10.50 (100.0%) | 12.00 (100.0%) | 13.50 (100.0%) | 15.00 (100.0%) |  | 18.00 (100.0%) |  |  | 12.52 (55.6%) |
| g-B |  |  |  |  | 15.00 (100.0%) | 16.50 (100.0%) | 18.00 (100.0%) | 19.49 (99.9%) | 19.61 (93.4%) | 19.41 (86.2%) |
| h-t4000 |  |  |  |  | 15.00 (100.0%) | 16.50 (100.0%) | 18.00 (100.0%) | 19.25 (98.7%) | 19.89 (94.7%) | 20.27 (90.1%) |
| h-t12000 |  |  |  |  | 15.00 (100.0%) | 16.50 (100.0%) | 18.00 (100.0%) | 19.50 (100.0%) | 19.65 (93.6%) | 19.52 (86.7%) |
| i |  |  |  |  | 15.00 (100.0%) | 16.50 (100.0%) | 18.00 (100.0%) | 19.43 (99.6%) | 19.68 (93.7%) | 19.15 (85.1%) |
| j |  |  |  |  | 15.00 (100.0%) | 16.50 (100.0%) | 18.00 (100.0%) | 19.38 (99.4%) | 20.06 (95.5%) | 20.61 (91.6%) |

**Window seed 21** (C = 15 req/s), goodput in prompt + output tokens/s

| config | 0.6C | 0.7C | 0.8C | 0.9C | 1.0C | 1.1C | 1.2C | 1.3C | 1.4C | 1.5C |
|---|---|---|---|---|---|---|---|---|---|---|
| a0 | 2577 | 3007 | 3436 | 3866 | 4295 |  | 5154 |  |  | 3611 |
| g-B |  |  |  |  | 4295 | 4725 | 5154 | 5580 | 5617 | 5555 |
| h-t4000 |  |  |  |  | 4295 | 4725 | 5154 | 5509 | 5696 | 5803 |
| h-t12000 |  |  |  |  | 4295 | 4725 | 5154 | 5584 | 5627 | 5589 |
| i |  |  |  |  | 4295 | 4725 | 5154 | 5563 | 5638 | 5482 |
| j |  |  |  |  | 4295 | 4725 | 5154 | 5548 | 5748 | 5896 |

**Window seed 24** (C = 12 req/s), goodput in requests/s, SLO share in brackets

| config | 0.6C | 0.7C | 0.8C | 0.9C | 1.0C | 1.1C | 1.2C | 1.3C | 1.4C | 1.5C |
|---|---|---|---|---|---|---|---|---|---|---|
| a0 | 7.19 (99.9%) | 8.40 (100.0%) | 9.54 (99.3%) | 10.38 (96.1%) | 10.62 (88.5%) |  | 8.18 (56.8%) |  |  | 4.60 (25.5%) |
| g-B |  |  |  |  | 12.00 (100.0%) | 13.18 (99.8%) | 13.40 (93.0%) | 13.50 (86.6%) | 13.44 (80.0%) | 13.09 (72.7%) |
| h-t12000 |  |  |  |  | 12.00 (100.0%) | 13.17 (99.8%) | 14.07 (97.7%) | 14.79 (94.8%) | 15.48 (92.1%) | 15.81 (87.8%) |
| i |  |  |  |  |  |  | 14.05 (97.6%) |  |  | 16.27 (90.4%) |
| j |  |  |  |  | 12.00 (100.0%) | 13.19 (99.9%) | 14.14 (98.2%) | 14.90 (95.5%) | 15.66 (93.2%) | 16.24 (90.2%) |

**Window seed 24** (C = 12 req/s), goodput in prompt + output tokens/s

| config | 0.6C | 0.7C | 0.8C | 0.9C | 1.0C | 1.1C | 1.2C | 1.3C | 1.4C | 1.5C |
|---|---|---|---|---|---|---|---|---|---|---|
| a0 | 3570 | 4167 | 4724 | 5139 | 5198 |  | 3775 |  |  | 2071 |
| g-B |  |  |  |  | 5953 | 6528 | 6458 | 6377 | 6242 | 5974 |
| h-t12000 |  |  |  |  | 5953 | 6511 | 6870 | 7172 | 7415 | 7622 |
| i |  |  |  |  |  |  | 6858 |  |  | 7696 |
| j |  |  |  |  | 5953 | 6523 | 6878 | 7218 | 7478 | 7693 |

**Window seed 52** (C = 26 req/s), goodput in requests/s, SLO share in brackets

| config | 0.6C | 0.7C | 0.8C | 0.9C | 1.0C | 1.1C | 1.2C | 1.3C | 1.4C | 1.5C |
|---|---|---|---|---|---|---|---|---|---|---|
| a0 | 15.47 (99.2%) | 17.99 (98.8%) | 20.29 (97.5%) | 22.44 (95.9%) | 23.51 (90.4%) |  | 17.52 (56.1%) |  |  | 12.09 (31.0%) |
| g-B |  |  |  |  | 26.00 (100.0%) | 28.60 (100.0%) | 31.20 (100.0%) | 33.80 (100.0%) | 30.73 (84.4%) | 29.29 (75.1%) |
| h-t12000 |  |  |  |  | 26.00 (100.0%) | 28.60 (100.0%) | 31.20 (100.0%) | 33.33 (98.6%) | 34.54 (94.9%) | 35.66 (91.4%) |
| i |  |  |  |  |  |  | 31.20 (100.0%) |  |  | 36.01 (92.3%) |
| j |  |  |  |  | 26.00 (100.0%) | 28.60 (100.0%) | 31.20 (100.0%) | 33.63 (99.5%) | 34.81 (95.6%) | 36.01 (92.3%) |

**Window seed 52** (C = 26 req/s), goodput in prompt + output tokens/s

| config | 0.6C | 0.7C | 0.8C | 0.9C | 1.0C | 1.1C | 1.2C | 1.3C | 1.4C | 1.5C |
|---|---|---|---|---|---|---|---|---|---|---|
| a0 | 3385 | 3937 | 4443 | 4918 | 5170 |  | 3985 |  |  | 2849 |
| g-B |  |  |  |  | 5686 | 6255 | 6823 | 7392 | 6785 | 6518 |
| h-t12000 |  |  |  |  | 5686 | 6255 | 6823 | 7294 | 7574 | 7839 |
| i |  |  |  |  |  |  | 6823 |  |  | 7908 |
| j |  |  |  |  | 5686 | 6255 | 6823 | 7358 | 7633 | 7910 |

## Repeated point: seed 21 at 1.5C (22.5 req/s)

| config | runs (req/s) | mean | token goodput runs | rejected | engine 503 | aborted late |
|---|---|---|---|---|---|---|
| h-t4000 | 20.27, 20.04, 20.23 | 20.18 | 5803, 5737, 5798 | 0 | 159-176 | 0 |
| h-t12000 | 19.52, 18.34, 19.36 | 19.07 | 5589, 5258, 5539 | 0 | 0 | 187-208 |
| i | 19.15, 19.34, 19.29 | 19.26 | 5482, 5535, 5521 | 17-19 | 0 | 179-185 |
| j | 20.61, 20.71, 20.61 | 20.64 | 5896, 5930, 5901 | 121-127 | 0 | 1-5 |

j's lowest run is above i's highest by 6.6% and above h-t4000's highest by
1.7%. The h-t12000 repeat at 18.34 is the only run with B* in this round that
had successes over the TPOT SLO (51 of 1399, p99 TPOT 51.0 ms against at
most 48.4 ms in every other B* run on this window). Nothing else in its
counts differs; I cannot explain it.

## Prediction log

i and j logged every accepted request: the uncorrected predicted wait for
the first token, the correction in force at admission, the actual wait, the
budget and how the request ended. "Qualifying" requests are those whose
predicted wait is at least half their budget, the only ones calibration
learns from. Ratios are actual / predicted wait over requests that got a
first token (`analysis/predictions.csv` has every run).

| window | rates | qualifying ratio p50 | qualifying ratio p90 | j's correction |
|---|---|---|---|---|
| 21 | 1.0-1.2C | no qualifying requests | | 1.00 throughout |
| 21 | 1.3-1.5C | 1.12-1.18 | 1.19-1.23 | 1.00 at first, up to 1.25-1.26 |
| 24 | 1.0C | 2 qualifying requests | | 1.00 throughout |
| 24 | 1.1-1.5C | 0.86-0.88 | 0.90-0.93 | 1.00 throughout |
| 52 | 1.0-1.2C | no qualifying requests | | 1.00 throughout |
| 52 | 1.3-1.5C | 0.82-0.85 | 0.85-0.87 | 1.00 throughout |

This matches the independent check of round 2: the step model's error is
steady within a window (p50 to p90 differ by about 0.05) and differs between
windows. On seed 21 first tokens come 12-18% later than predicted, so j's
correction rises to about 1.25. It first rises after 24% of the accepted
requests at 1.5C (30% at 1.4C, 41% at 1.3C), once 16 qualifying samples
exist, and stays between 1.18 and 1.26 after that. On seeds 24 and 52 first
tokens come earlier than predicted, the correction stays at its floor of 1,
and j behaves exactly like i (K2's ratios of 0.998-1.006).

Over all accepted requests, including the short predictions that do not
qualify, the ratio's median is 1.43 on seed 21 at 1.0C and falls to
1.12-1.17 at 1.5C: a short predicted wait is mostly fixed overhead the model does not
include, which is why such requests are left out of calibration.

**Accepted but late, before and after calibration** (requests accepted
whose first token did not arrive within the budget; this counts a first
token that arrived just after the budget too, so it can exceed the client's
count of aborted requests):

| window | rate | i | j |
|---|---|---|---|
| 21 | 1.3C | 4 (0.2%) | 1 (0.1%) |
| 21 | 1.4C | 77 (4.8%) | 8 (0.5%) |
| 21 | 1.5C, three runs | 187, 193, 186 (11.7-12.1%) | 5, 2, 5 (0.1-0.3%) |
| 24, 52 | every rate run | 0 | 0 |

j turns those late aborts into rejections at admission (121-127 per run at
1.5C against i's 17-19), and because a rejected request costs the engine
nothing, more of the remaining ones meet the SLO.

## Step model against the measured TPOT

With a budget of 327 tokens per step, the step model gives steps of 36.5 ms
(256 decoding sequences, 71 prefill tokens) to 45.0 ms (no decoding, 327
prefill tokens). At 1.2C and above, the p99 TPOT of the B* configurations was
39.2-40.3 ms on seed 52, 40.4-42.3 ms on seed 24 and 41.4-48.4 ms on seed 21
(51.0 ms in the one h-t12000 repeat above). Seed 21 exceeds the model's
longest step by up to 7%, the same direction as in round 2 (48.1 against
45.0 ms): its requests carry longer contexts than the 8-token prompts the
decode cost was measured with. a0's steps run up to the default 2048 tokens,
and its p99 TPOT at 1.5C was 69.6, 205.3 and 188.6 ms on seeds 21, 24 and 52,
with 44-71% of its successes over the 50 ms TPOT SLO.

## Step model and B* on this machine, next to round 2

| | round 2 (EPYC 7742, driver 595) | round 3 (EPYC 7B13, driver 580) |
|---|---|---|
| step_base | 15.01 ms | 15.32 ms |
| per decoding sequence | 0.0653 ms | 0.0577 ms |
| per prefill token | 0.0977 ms | 0.0907 ms |
| decode fit, mean abs. error | 4.9% | 4.2% |
| prefill fit, mean abs. error | 5.6% (L = 128: -19.6%) | 5.2% (L = 128: -18.0%) |
| B* = floor((45 ms - base) / per-token cost) | 307 | 327 |
| validation on seed 114, p99 TPOT at 64 / 128 | 32.1 / 44.9 ms | 33.6 / 44.2 ms |
| p99 TTFT at 64 / 128 | 0.68 / 2.38 s | 0.37 / 2.17 s |
| corrected | no | no |

Decode errors at N = 1, 16, 32, 64, 128, 192, 256: -3.5, -1.1, -4.3, +2.2,
+7.0, +5.8, -5.7%; the decode cost is again convex in N. B* is above 256, so
`--max-num-seqs` stays at its default. The validation used the round 2 rule:
p99 TPOT at 128 concurrent requests within 50 ms, otherwise B* would have been
lowered to floor(B* × 45 / p99) and validated once more.

## Code changes in this round

From the independent check of round 2:

- `record_first_output` no longer advances `state_seq`; a first token changes
  nothing a snapshot reports, and `docs/design.md` lists the events that do.
- A token-budget worker rejects requests without a prompt length
  (`synthetic-v1`) at the RPC entry as `INVALID_INPUT`, the path a malformed
  payload takes, instead of failing in admission. Each policy declares
  `needs_prompt_tokens`.

New:

- Policies return a `Decision` from `decide()`. A policy that predicts the
  first token adds a `Prediction` (the uncorrected wait and the correction
  applied), and the state reports each predicted record's actual wait back
  through `record_wait()`, under the state lock: at the first token, or at
  the end of a record stopped without one after its deadline.
- `TokenBudgetDeadline(calibrate=True)` keeps the latest 64 qualifying
  actual / predicted ratios and multiplies the predicted wait by max(1, their
  nearest-rank 90th percentile), 1 below 16 samples. The constants are named
  in `policy.py`. Known limit, also in `docs/design.md`: once the correction
  exceeds 2, no accepted request qualifies any more and the correction
  freezes.
- `--prediction-log` writes one CSV row per accepted request from a thread
  of its own, so the state lock does no I/O.
- Run rows add `slo_met_share` and `slo_token_goodput_per_second`; request
  timings add `prompt_tokens` and `attempt_id`.

## What is unreliable or unexplained

- **Another machine.** Each round ran on a different host. This one has
  round 1's CPU and driver and is faster than round 2's: a0 at seed 21, 1.5C
  went from 7.07 (round 2) to 12.52 req/s, g-B from 16.56 to 19.41. Numbers
  across rounds compare only loosely, and the K3 prediction was off for that
  reason.
- **C was not remeasured.** The multiples of C are round 1's capacities, so
  "1.2C" is not the same relative load on this machine. On seed 21, a0 still
  met every SLO at 1.2C.
- **Single runs.** Every point except seed 21 at 1.5C ran once. At that
  point i and j varied by 0.2 and 0.1 req/s, h-t4000 by 0.2, h-t12000 by 1.2.
  The differences between j and h elsewhere (0-3%) are of the size of
  h-t12000's spread.
- **The h-t12000 outlier** described above is unexplained.
- **Calibration only raises predictions.** On seeds 24 and 52 the step model
  overestimates the wait by 10-18%, so i and j reject some requests that
  would have made their deadline (j rejected 118 on seed 24 and 93 on seed 52
  at 1.5C with no late first tokens). A correction allowed below 1 might gain
  there; that was not tested.
- **The first quarter of a run is uncalibrated.** j needs 16 qualifying
  samples, so on seed 21 the first 24-41% of its accepted requests ran with a
  correction of 1. None of j's late requests came from that part: all 21
  were admitted with a correction of 1.18-1.26. So the remaining misses are
  not a warm-up effect; within a correction of about 1.25 some requests are
  still slower than the 90th percentile predicts, as a 90th percentile
  allows.
- **The correction freezes above 2.** Not reached here (maximum 1.26), so
  that limit was not exercised.
- **The engine queues requests under every B* configuration** (up to 64
  waiting under i and j), by design: the worker leaves queueing to the engine.
  No run had a preemption, no output length was wrong, and no request hit a
  transport error, an invalid response or an unknown status.
- **Engine logs** are from the last start of each engine group. The
  batched327 and both h groups were started again for the repeats, so their
  logs cover only the repeats; `default.log` covers the a0 runs. The
  validation's output is in `validate-b327/validate.log`.

## Files

| path | contents |
|---|---|
| `manifest.json` | machine, software, step model, B*, rates, engine groups, run times |
| `step-model/` | `step_model.json` with both fits, and its log |
| `validate-b327/` | the validation's per-request CSV, fitted latency model and log |
| `runs/` | one CSV per job from `compare_policies.py`; per-request timings (`*-requests.csv`); i and j prediction logs (`*-predictions.csv`); engine `/metrics` before and after every run (`*.prom`) |
| `analysis/` | `tables.md` (every run in full, capacities, K1-K4, prediction-log statistics), `all_runs.csv`, `predictions.csv` |
| `engine-logs/` | vLLM logs, gzipped |
| `scripts/` | `round3.py` (driver), `analyze3.py`, `start_engine.sh`, the three step scripts, jobs and capacities |
| `round3.log` | the driver's output |

Workload files are left out; `compare_policies.py` rebuilds them byte for
byte from `data/BurstGPT_1.csv`, the seeds and the rates (their SHA256 is in
every run row). `analyze3.py` reads them, when given, only to order j's
correction by arrival time.
