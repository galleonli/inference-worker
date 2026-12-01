# Round 2 on one RTX 4090 (2026-12-01): token budget per step

Qwen/Qwen2.5-7B-Instruct on vLLM 0.34.0 (`vllm/vllm-openai:v0.34.0`), one
rented RTX 4090. This is not the round 1 machine; `manifest.json` records
both. The SLO, the deadlines and the trace windows are the same as in round 1
(`../2026-11-30-rtx4090/`). A request counts towards goodput if its TTFT is at
most 2 s and its TPOT at most 50 ms. Every configuration gives up on a request
whose first token has not arrived 2 s after its arrival.

Round 1 found that on seeds 24 and 52 almost every miss was a TPOT miss, and
the worker's DeadlineAware never rejected anything, because its slots never
filled. The hypothesis for this round: an engine step takes about a fixed time
plus a cost per token it processes, and with vLLM's default budget of 2048
tokens per step a step can take about 200 ms. Capping the tokens per step so
that every step fits the TPOT SLO should remove the TPOT misses. The idea of
a fixed token budget per step, sized so that a step never stalls the decoding
requests, comes from Sarathi-Serve (Agrawal et al., "Taming
Throughput-Latency Tradeoff in LLM Inference with Sarathi-Serve", OSDI 2024).

The main gain in this round comes from setting the engine's
`--max-num-batched-tokens` from the step model. The worker's token-budget
policy (`i`) adds to that on some points and not on others; see below.

| Directory | What it holds |
| --- | --- |
| `engine-checks/` | `vllm serve --help` and the vLLM source lines behind the two checks below. |
| `step-model/` | `step_model.json` and the measurement log. |
| `validate-b307/` | The seed 114 validation at B* = 307, with that engine's log. |
| `overhead/` | Worker overhead on the B* = 307 engine. |
| `runs/` | One CSV per configuration and window, engine snapshots, per-request timings. |
| `analysis/` | `tables.md` (every run with every metric), `all_runs.csv`, `goodput.png`. |
| `engine-logs/` | One vLLM log per engine group, gzipped. |
| `scripts/` | The driver, engine start script, analysis and plot scripts, job files. |

## Two engine facts

Both checked in vLLM 0.34.0's source (`engine-checks/vllm-scheduler-source.txt`):

- **Decode tokens count against `max_num_batched_tokens`.** Each step's
  `token_budget` starts at `max_num_scheduled_tokens`, which defaults to
  `max_num_batched_tokens`. The scheduler serves the running requests first and
  takes each one's new tokens, one per decoding request, out of that budget
  before any waiting prompt is prefilled.
- **`max_num_batched_tokens` must be at least `max_num_seqs`.**
  `SchedulerConfig` raises `ValueError` otherwise.

`vllm serve --help` lists no flag that bounds a step's duration or schedules
by a latency SLO. Related flags, none of them used here:
`--max-num-queued-tokens` (rejects new requests with 503 once the prompt
tokens waiting for prefill exceed a limit; its help calls it a TTFT QoS
mechanism; used by `b2` and `h`), `--max-num-queued-reqs`,
`--prefill-schedule-interval` (prefill only every N steps),
`--long-prefill-token-threshold` and its adaptive variant (caps the prefill
chunk of long prompts), `--max-num-active-seqs` (caps running requests below
`max_num_seqs`), `--max-num-scheduled-tokens`, and `--scheduling-policy
priority`.

## Step model and B*

Measured with `bench/step_model.py` on an engine with default flags
(`step-model/`):

| Parameter | Value |
| --- | --- |
| `step_base_ns` | 15.01 ms |
| `ns_per_decoding_sequence` | 0.0653 ms |
| `ns_per_prefill_token` | 0.0977 ms |
| `tokens_per_step` (B*) | floor((45 − 15.01) / 0.0977) = **307** |

Decode fit, TPOT = step_base + c × N (median TPOT of N requests with 8 prompt
and 300 output tokens). Error is (predicted − measured) / measured:

| N | 1 | 16 | 32 | 64 | 128 | 192 | 256 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| measured (ms) | 15.91 | 16.37 | 17.79 | 18.63 | 21.47 | 26.16 | 33.76 |
| predicted (ms) | 15.08 | 16.06 | 17.10 | 19.19 | 23.37 | 27.55 | 31.73 |
| error | −5.2% | −1.9% | −3.9% | +3.0% | +8.9% | +5.3% | −6.0% |

Prefill fit, TTFT = d + b × L (median of 5 lone requests with 2 output
tokens). Only b is used; d = 9.46 ms:

| L | 128 | 256 | 512 | 1024 | 1536 | 2000 |
| --- | --- | --- | --- | --- | --- | --- |
| measured (ms) | 27.31 | 33.57 | 56.57 | 106.24 | 157.39 | 208.61 |
| predicted (ms) | 21.96 | 34.47 | 59.47 | 109.48 | 159.49 | 204.82 |
| error | −19.6% | +2.7% | +5.1% | +3.0% | +1.3% | −1.8% |

Mean absolute errors are 4.9% (decode) and 5.6% (prefill). The decode cost is
not linear: the measured TPOT grows by 0.04 ms per sequence between 1 and 64
and by 0.12 ms per sequence between 192 and 256. The straight line
overestimates the middle and underestimates both ends.

B* = 307 is at least 256, the default `--max-num-seqs`, so the B* engines
keep `--max-num-seqs` at 256. B*/2 = 153 is below it, so that engine runs
`--max-num-seqs 153`.

## Validation on the calibration window

`bench/calibrate.py` on seed 114 with `--levels 64 128`, engine at
`--max-num-batched-tokens 307` (`validate-b307/`):

| Concurrency | TTFT p50 / p99 (ms) | TPOT p50 / p99 (ms) |
| --- | --- | --- |
| 64 | 92 / 680 | 27.5 / 32.1 |
| 128 | 279 / 2379 | 43.6 / 44.9 |

At 128 the p99 TPOT is 44.9 ms, within 50 ms, so B* was not corrected and
stayed 307 for every run below. The cost shows in TTFT. Round 1's calibration
on the default engine (2048 tokens per step) had p99 TTFT of 0.25 s at 64 and
0.59 s at 128; at 307 tokens per step it is 0.68 s at 64 and 2.38 s at 128.

## Worker overhead

`overhead.py` on the B* = 307 engine, 224 requests at 1 req/s (`overhead/`).
Through the worker minus straight to the engine: TTFT p50 / p95 / p99 −1.2 /
−2.4 / −6.1 ms, TPOT p50 / p95 / p99 +0.15 / +0.68 / −0.56 ms. All 224
requests met the SLO both ways. The differences are noise.

## Configurations

| Config | Engine flags | Worker |
| --- | --- | --- |
| `a0` | defaults (2048 tokens per step, 256 sequences) | passthrough |
| `b2-t5000` | `--max-num-seqs 64 --max-num-queued-tokens 5000` | passthrough |
| `g-B` | `--max-num-batched-tokens 307` | passthrough |
| `g-B-half` | `--max-num-batched-tokens 153 --max-num-seqs 153` | passthrough; seeds 24 and 52 at 1.2C and 1.5C |
| `g-B-double` | `--max-num-batched-tokens 614` | passthrough; seeds 24 and 52 at 1.2C and 1.5C |
| `h-tT` | `--max-num-batched-tokens 307 --max-num-queued-tokens T` | passthrough |
| `i` | `--max-num-batched-tokens 307` | token-budget: 256 slots, queue 64, `step_model.json`, 307 tokens per step |

`h` was planned with T = 4000, 8000, 12000 and 16000. Its best value landed
on the smallest limit (seed 21, 1.5C: 19.11 at T = 4000) and on the largest
(seed 52, 1.2C: 31.20 at T = 16000), so one more limit was added in each
direction. Below, the next step of 4000 would be zero, so it was T = 2000.
Above, it was T = 20000. After that, no point's best value lay only on an edge.
T = 20000 ties for best at two points (seed 24 at 1.0C, seed 52 at 1.2C).
There it matches T = 16000 and equals the arrival rate, which no limit can
exceed, so no further limit was added.

At 1.5C, `g-B` reached 74%, 62% and 66% of the arrival rate on seeds 21, 24
and 52, under the 95% that would have added a 2.0C run, so no window was run
at 2.0C.

C is round 1's capacity per window (15, 12, 26 req/s), measured there with a
64-sequence engine on another machine. It only sets the rates here. Every
comparison below is within this round.

## Goodput per window

SLO goodput in req/s. Every run's status counts, rejections (worker and engine
503), TTFT and TPOT p50 / p99, share of successes over the TPOT SLO, engine
max waiting and preemptions are in `analysis/tables.md`. The plot is
`analysis/goodput.png`; its h line is the best limit at each rate.

**Window seed 21** (C = 15 req/s, 1607 requests)

| Config | 1.0C (15) | 1.2C (18) | 1.5C (22.5) |
|---|---|---|---|
| a0 | 15.00 | 18.00 | 7.07 |
| b2-t5000 | 14.53 | 14.73 | 15.33 |
| g-B | 15.00 | 18.00 | 16.56 |
| h-t2000 | 15.00 | 17.66 | 18.71 |
| h-t4000 | 15.00 | 17.81 | 19.11 |
| h-t8000 | 15.00 | 18.00 | 17.12 |
| h-t12000 | 15.00 | 18.00 | 16.56 |
| h-t16000 | 15.00 | 18.00 | 16.59 |
| h-t20000 | 15.00 | 18.00 | 16.38 |
| i | 15.00 | 18.00 | 16.79 |

**Window seed 24** (C = 12 req/s, 1206 requests)

| Config | 1.0C (12) | 1.2C (14.4) | 1.5C (18) |
|---|---|---|---|
| a0 | 9.39 | 6.88 | 3.39 |
| b2-t5000 | 9.47 | 7.44 | 3.54 |
| g-B-half |  | 10.93 | 8.63 |
| g-B | 12.00 | 12.48 | 11.19 |
| g-B-double |  | 6.40 | 2.31 |
| h-t2000 | 11.02 | 12.60 | 13.91 |
| h-t4000 | 11.76 | 13.28 | 14.75 |
| h-t8000 | 11.93 | 13.55 | 14.72 |
| h-t12000 | 11.99 | 13.53 | 15.00 |
| h-t16000 | 12.00 | 13.07 | 12.91 |
| h-t20000 | 12.00 | 12.56 | 11.70 |
| i | 12.00 | 13.74 | 15.36 |

**Window seed 52** (C = 26 req/s, 1213 requests)

| Config | 1.0C (26) | 1.2C (31.2) | 1.5C (39) |
|---|---|---|---|
| a0 | 21.20 | 14.17 | 10.03 |
| b2-t5000 | 21.78 | 13.99 | 11.54 |
| g-B-half |  | 22.09 | 19.16 |
| g-B | 26.00 | 31.20 | 25.72 |
| g-B-double |  | 12.19 | 6.72 |
| h-t2000 | 25.21 | 28.22 | 31.80 |
| h-t4000 | 25.74 | 29.32 | 32.99 |
| h-t8000 | 26.00 | 30.40 | 33.34 |
| h-t12000 | 26.00 | 30.89 | 34.37 |
| h-t16000 | 26.00 | 31.20 | 27.43 |
| h-t20000 | 26.00 | 31.20 | 25.98 |
| i | 26.00 | 30.99 | 34.53 |

**Repeats.** Seed 24 at 14.4 req/s and seed 52 at 31.2 req/s were run three
times for `a0`, `g-B`, the best `h` at that point and `i`:

| Window | Rate | Config | Goodput min – max | Range |
| --- | --- | --- | --- | --- |
| 24 | 14.4 | a0 | 6.88 – 7.06 | 0.18 |
| 24 | 14.4 | g-B | 12.47 – 12.51 | 0.05 |
| 24 | 14.4 | h-t8000 | 13.54 – 13.55 | 0.01 |
| 24 | 14.4 | i | 13.74 – 13.78 | 0.04 |
| 52 | 31.2 | a0 | 14.10 – 14.25 | 0.15 |
| 52 | 31.2 | g-B | 31.20 – 31.20 | 0.00 |
| 52 | 31.2 | h-t16000 | 31.20 – 31.20 | 0.00 |
| 52 | 31.2 | i | 30.99 – 31.02 | 0.03 |

The ranges are at most 0.18 req/s. On seed 24 the order `i` > `h-t8000` >
`g-B` > `a0` holds beyond every range. On seed 52, `g-B` and `h-t16000` meet
the SLO for every request in all three runs, and `i` stays 0.2 req/s below
them because it rejects 7 or 8 requests per run (0.6–0.7%).

## Where the misses went

On seeds 24 and 52, `a0` and `b2-t5000` lose most of their goodput to TPOT:
47–78% of their successes at 1.2C and 1.5C miss the 50 ms TPOT SLO, with p99
TPOT of 100–218 ms. Every configuration with a budget of 307 or 153 tokens
has **no** success over the TPOT SLO at any point. At 1.2C and 1.5C their
p99 TPOT is 39.8–48.7 ms at B* and 24.4–25.0 ms at B*/2. Their misses move to
the first token instead:

- `g-B` and `g-B-half` reject nothing. Their misses are requests whose first
  token is late, aborted at 2 s. For `g-B` that is 154 and 450 on seed 24 at
  1.2C and 1.5C, and 0 and 409 on seed 52. `g-B-half` prefills half as fast
  and loses more: 275 and 617 on seed 24, 345 and 614 on seed 52. The p99
  TTFT of the requests that succeed sits at the deadline (1.8–2.0 s).
- `h` rejects at the engine (HTTP 503) instead. With T = 2000 or 4000 it has
  no late aborts at any point. With larger limits, late aborts come back
  where the limit stops binding: at T = 8000 and 12000 on seed 21 at 1.5C
  (268 and 357), at T = 16000 and 20000 on all three windows at 1.5C and on
  seed 24 at 1.2C. A smaller T rejects more and gives a lower TTFT: on seed
  24 at 1.5C, T = 4000 rejects 218 with p99 TTFT 675 ms, while T = 12000
  rejects 201 with p99 TTFT 1847 ms.
- `i` rejects in the worker and also has no late aborts on seeds 24 and 52
  (55 and 177 rejected on seed 24, 8 and 139 on seed 52). On seed 21 at 1.5C
  it still has 298 late aborts next to 42 rejections.
- `g-B-double` (614 tokens) has p99 TPOT of 70–75 ms, and 53–82% of its
  successes miss the TPOT SLO. Its goodput is below `a0` at all four of its
  points. a0's p99 TPOT is higher, but a0's long steps happen only while it
  prefills. At 614 tokens nearly every step is long, and TPOT is a mean over
  the request's tokens. This explanation was not tested.

## Predictions and outcomes

The criteria were written before the runs and are quoted as given:

> - H1：seed 24 和 seed 52 在 1.2C 下，g-B* 的成功请求中 TPOT 超过 50 ms 的比例低于 5%（第一轮约 45%）。
> - H2：seed 24 和 seed 52 上，B* 各配置中最好的 SLO goodput，在 1.2C 不低于 a0 的 1.3 倍，在 1.5C 不低于 a0 的 2 倍。预测值：seed 24 为 11 到 13 req/s，seed 52 为 27 到 33 req/s。
> - H3：i 在每个点上与 h 中最好的一个相差不超过 3%。
> - H4：seed 21 在 1.0C 和 1.2C 下，g-B* 不比 a0 低 3% 以上。seed 21 在 1.5C 的预测值是 19 到 22 req/s。

In English: H1, under g-B at 1.2C on seeds 24 and 52, fewer than 5% of
successes exceed 50 ms TPOT (about 45% in round 1). H2, on seeds 24 and 52 the
best B* configuration reaches at least 1.3 times a0's goodput at 1.2C and 2
times at 1.5C, predicted 11–13 req/s on seed 24 and 27–33 req/s on seed 52.
H3, i is within 3% of the best h at every point. H4, on seed 21 at 1.0C and
1.2C g-B is not more than 3% below a0, and seed 21 at 1.5C is predicted at
19–22 req/s. "B* configurations" below are `g-B`, every `h` and `i`.

| | Point | Measured | Criterion | Result |
| --- | --- | --- | --- | --- |
| H1 | seed 24, 1.2C | `g-B`: 0 of 1052 successes over 50 ms (0.0%) | < 5% | **pass** |
| H1 | seed 52, 1.2C | `g-B`: 0 of 1213 successes over 50 ms (0.0%) | < 5% | **pass** |
| H2 | seed 24, 1.2C | best B* 13.74 (`i`), `a0` 6.88: 2.00× | ≥ 1.3× | **pass** |
| H2 | seed 24, 1.5C | best B* 15.36 (`i`), `a0` 3.39: 4.53× | ≥ 2× | **pass** |
| H2 | seed 52, 1.2C | best B* 31.20 (`g-B`, `h-t16000`, `h-t20000`), `a0` 14.17: 2.20× | ≥ 1.3× | **pass** |
| H2 | seed 52, 1.5C | best B* 34.53 (`i`), `a0` 10.03: 3.44× | ≥ 2× | **pass** |
| H3 | seed 21, 1.0C / 1.2C | `i` 15.00 / 18.00, best `h` 15.00 / 18.00: 0% | ≤ 3% | **pass** |
| H3 | seed 21, 1.5C | `i` 16.79, best `h` 19.11 (`h-t4000`): 12.2% | ≤ 3% | **fail** |
| H3 | seed 24, 1.0C / 1.2C / 1.5C | `i` 12.00 / 13.74 / 15.36, best `h` 12.00 / 13.55 / 15.00: 0% / 1.4% / 2.4% | ≤ 3% | **pass** |
| H3 | seed 52, 1.0C / 1.2C / 1.5C | `i` 26.00 / 30.99 / 34.53, best `h` 26.00 / 31.20 / 34.37: 0% / 0.7% / 0.5% | ≤ 3% | **pass** |
| H4 | seed 21, 1.0C | `g-B` 15.00, `a0` 15.00 | ≥ 0.97 × `a0` | **pass** |
| H4 | seed 21, 1.2C | `g-B` 18.00, `a0` 18.00 | ≥ 0.97 × `a0` | **pass** |

The predicted values, against what was measured:

| Prediction | Measured | Inside? |
| --- | --- | --- |
| seed 24: best B* 11–13 req/s | 13.74 at 1.2C, 15.36 at 1.5C | no, both above |
| seed 52: best B* 27–33 req/s | 31.20 at 1.2C, 34.53 at 1.5C | 1.2C yes, 1.5C above |
| seed 21 at 1.5C: 19–22 req/s | `g-B` 16.56; best B* 19.11 (`h-t4000`) | `g-B` no, below; best B* yes |

H1, H2 and H4 pass. H3 fails at one of nine points: on seed 21 at 1.5C, `i`
admits requests whose first token then comes late (298 aborted after 2 s,
next to 42 rejected), while `h-t4000` rejects 242 at the engine and aborts
none. `i`'s prediction takes the number of decoding sequences at admission
as fixed. On this window, with about 140 output tokens per request, the
requests admitted earlier keep decoding and more of them start decoding while
the candidate waits, so each step has less room for prefill than predicted
and the first token comes later. That reading fits the counts, but it was not
checked against `i`'s own predictions, which were not logged.

> **Correction (round 3).** That reading is wrong. An independent check
> rebuilt `i`'s predictions from each request's arrival and first-token
> times: on seed 21 the first token came 1.11-1.24 times the predicted wait,
> on seeds 24 and 52 0.84-0.92 times. With about 150 requests decoding, a
> step on seed 21 took 46-48 ms where the step model, whose decode cost was
> measured with 8-token prompts, gives 40 ms. Round 3 logged the predictions
> and found the same ratios; see `../2026-12-01-rtx4090-round3/README.md`.

Elsewhere `i` is level with the best `h` or slightly
above it (seed 24 at 1.2C, beyond the repeat ranges), without a limit to
tune per window. The best `h` limit moved with the window and the rate: at
1.5C it was 4000 on seed 21 and 12000 on seeds 24 and 52, and at 1.2C it was
8000 on seed 24 and 16000 (tied with 20000) on seed 52.

## Step model against the measured TPOT

The step model predicts the duration of a step from what it holds. A step
with its budget full lies between two cases. In the shortest, as many
sequences decode as the engine allows (256, or 153 for `g-B-half`) and the
rest of the budget is prefill: `step_base + c × S + b × (budget − S)`. In the
longest, the whole budget is prefill: `step_base + b × budget`. A saturated
engine's TPOT should therefore fall in that range:

| Budget | Predicted step range (ms) | Measured TPOT p99 range at 1.2C and 1.5C (ms) |
| --- | --- | --- |
| 153 (`g-B-half`, 153 sequences) | 25.0 – 30.0 | 24.4 – 25.0 |
| 307 (`g-B`) | 36.7 – 45.0 | 39.9 – 48.1 |
| 614 (`g-B-double`) | 66.7 – 75.0 | 70.2 – 74.6 |
| 2048 (`a0`) | 206.8 – 215.1 | 41.8 – 218.0 |

At 614 tokens the model is right. At 307 the measured p99 TPOT exceeds the
model's longest step on seed 21 (48.1 ms against 45.0 ms, 7% more). At 153 it
sits at or just below the bottom of the range. For a0 the range is the longest step, and
TPOT, a mean over a request's gaps, reaches it only on the most loaded points
(218.0 ms on seed 24 at 1.5C). Where the model is off:

- The decode cost is convex, not linear (table above): the line
  underestimates a step with 256 decoding sequences by 6%.
- The decode measurement uses 8-token prompts. Seed 21's requests have about
  140-token prompts and 140-token outputs, so its decoding sequences carry
  longer contexts. Attention cost grows with context, which a constant cost
  per sequence does not capture. This may explain the 48.1 ms, but it was not
  measured.
- The prefill line underestimates short prompts by 20% (L = 128), where the
  fixed per-request cost dominates.

## Limits

- The machine differs from round 1's (EPYC 7742 and driver 595 here, EPYC
  7B13 and driver 580 there). `a0`, vLLM's defaults in both rounds, did worse
  here: on seed 21 at 1.5C 7.07 against 11.13 in round 1, on seed 24 at 1.2C
  6.88 against 7.92, and on seed 52 at 1.2C 14.17 against 16.51. The H2
  ratios use this round's `a0`.
- C comes from round 1 and was not remeasured, so "1.2C" is not the same load
  relative to this machine's capacity.
- Repeats exist only for seed 24 at 14.4 and seed 52 at 31.2. A difference at
  any other point is a single run.
- `i`'s first-token predictions were not logged, so how far they were from
  the actual first tokens is not known.
- The engine holds waiting requests under every B* configuration, `i`
  included (up to 59 under `i`). That is expected here: with 307 tokens per
  step the engine can prefill only part of a burst per step, and `i` lets the
  engine queue by design. It is not the worker-slot overflow flagged in the
  first round. No run had a preemption.
- The `h` limits 2000 and 20000 were added after the first four were run, as
  planned. The repeats use the best `h` after that extension.
- Each engine log in `engine-logs/` is from the last start of that engine
  group. The `default` and `batched307` groups were started again for the
  repeats, so their logs cover only the repeats; the log of the validation
  engine is kept in `validate-b307/`.
- A worker started with `--policy token-budget` still accepts `synthetic-v1`
  requests, and admitting one fails because it has no prompt length. Every
  request in these runs was `llm-v1`.
