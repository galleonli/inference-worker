# Results on one RTX 4090 (2026-11-30)

Qwen/Qwen2.5-7B-Instruct on vLLM 0.34.0, one rented RTX 4090. The worker
forwards requests to an unmodified `vllm serve` over `/v1/completions`. The
machine and software are in `manifest.json`. Every number below comes from the
files in this directory. Seed 52's 1.0C and 1.5C runs come from the phase C
pilot; the other seed 52 rates come from the main run.

| Directory | What it holds |
| --- | --- |
| `b2-engine-checks/` | Checks that the engine does what the executor assumes (token counts, aborts, queue limits). |
| `calibration/` | First calibration, on the seed 0 window. Superseded by `calibration-seed114/`. |
| `calibration-seed114/` | Latency model and slot count used by every phase C run. |
| `overhead/` | Low-rate run straight to the engine and through a passthrough worker. |
| `b4-capacity/` | Capacity sweeps of config `a` on the three windows. |
| `phase-c/` | The policy comparison: `runs/` (CSVs, engine snapshots, per-request timings), `analysis/` (tables, plot, client vs engine), `engine-logs/`, `scripts/`. |

## Setup

**SLO.** A request counts towards goodput if its TTFT (from the scheduled
arrival to the first token) is at most 2 s and its TPOT (mean gap between later
tokens) is at most 50 ms. Goodput is those requests divided by the window. The
deadline is the first-token deadline, arrival + 2 s.

**Workloads.** Each window is 600 s of `BurstGPT_1.csv`, rescaled to a target
rate with the BurstGPT paper's RPS scaling. Trace rows with zero response
tokens are failed requests and are dropped before scaling. The windows are the
first three seeds whose 600 s hold at least 1000 requests after the failed rows
are dropped:

| Window | Requests | Failed rows dropped | Prompt tokens p50 / p90 | Output tokens p50 / p90 | C (req/s) |
| --- | --- | --- | --- | --- | --- |
| seed 21 | 1607 | 0 | 140 / 153 | 139 / 168 | 15 |
| seed 24 | 1206 | 1 | 497 / 590 | 35 / 73 | 12 |
| seed 52 | 1213 | 2 | 200 / 211 | 7 / 7 | 26 |

C is the rate at which config `a` reached its highest goodput in the B4 sweep
(`b4-capacity/`). Each window is run at 0.6, 0.8, 1.0, 1.2 and 1.5 times its
own C. A higher rate compresses the same 600 s of trace into a shorter window.

**Calibration** (`calibration-seed114/`, 100 requests spread over the seed 114
window's full prompt and output range, the same requests at every
concurrency). The slot count is the highest concurrency whose p99 TPOT stays
within 50 ms:

| Concurrency | p99 TPOT (ms) | TTFT fit error (MAPE) | Slot time fit error (MAPE) |
| --- | --- | --- | --- |
| 1 | 16.1 | 5.9% | 0.2% |
| 8 | 18.8 | 9.2% | 2.3% |
| 16 | 19.9 | 7.1% | 3.8% |
| 32 | 22.7 | 12.8% | 4.6% |
| **64** | **31.8** | **17.1%** | **4.6%** |
| 128 | 54.5 | 39.0% | 7.4% |

At 64 slots: first token = 85.4 µs × prompt tokens + 79.1 ms; each later
token adds 27.4 ms. The window's median output is 121 tokens, which config `f`
assumes for every request.

**Overhead** (`overhead/`, 224 requests at 1 req/s). Through the worker minus
straight to the engine: TTFT p50 / p95 / p99 −18 / −58 / −3 ms, TPOT p50 /
p95 / p99 +0.3 / +0.2 / −5.5 ms. The differences change sign, so they are
noise, not a cost of the worker.

**Configurations.** Every configuration runs 64 worker slots. Every engine
except `a0`'s runs with `--max-num-seqs 64`.

| Config | Worker | Engine flags beyond `--max-num-seqs 64` |
| --- | --- | --- |
| `a0` | passthrough | none, and `--max-num-seqs` left at the default 256 |
| `a` | passthrough | none |
| `b-r80`, `b-r128`, `b-r320` | passthrough | `--max-num-queued-reqs` 80 / 128 / 320 (64 + Q) |
| `b2-t5000`, `b2-t20000`, `b2-t80000` | passthrough | `--max-num-queued-tokens` 5000 / 20000 / 80000 |
| `c-q16`, `c-q64`, `c-q256` | bounded FIFO, queue Q = 16 / 64 / 256 | none |
| `d-w32000`, `d-w128000`, `d-w512000` | work-capped FIFO, queue 256, cap 32 / 128 / 512 s of predicted work | none |
| `e` | deadline-aware, queue 256, true output lengths | none |
| `f` | deadline-aware, queue 256, every output assumed 121 tokens | none |

## Goodput per window

SLO goodput in req/s. Each window has its own table; numbers are never
averaged across windows. The plot is `phase-c/analysis/goodput.png`.

**Window seed 21** (C = 15)

| Config | 0.6C | 0.8C | 1.0C | 1.2C | 1.5C |
| --- | --- | --- | --- | --- | --- |
| a0 | 9.00 | 12.00 | 15.00 | 18.00 | 11.13 |
| a | 9.00 | 12.00 | 14.64 | 14.62 | 14.48 |
| b-r80 | 9.00 | 12.00 | 14.39 | 14.76 | 15.33 |
| b-r128 | 9.00 | 12.00 | 14.65 | 14.61 | 14.65 |
| b-r320 | 9.00 | 12.00 | 14.62 | 14.64 | 14.65 |
| b2-t5000 | 9.00 | 12.00 | 14.67 | 14.99 | 15.49 |
| b2-t20000 | 9.00 | 12.00 | 14.65 | 14.73 | 14.65 |
| b2-t80000 | 9.00 | 12.00 | 14.63 | 14.67 | 14.59 |
| c-q16 | 9.00 | 12.00 | 14.32 | 14.80 | 15.32 |
| c-q64 | 9.00 | 12.00 | 14.62 | 14.48 | 14.49 |
| c-q256 | 9.00 | 12.00 | 14.63 | 14.70 | 14.45 |
| d-w32000 | 9.00 | 12.00 | 14.13 | 14.57 | 15.16 |
| d-w128000 | 9.00 | 12.00 | 14.63 | 15.11 | 15.63 |
| d-w512000 | 9.00 | 12.00 | 14.59 | 14.63 | 14.52 |
| e | 9.00 | 12.00 | 14.52 | 14.93 | 15.70 |
| f | 9.00 | 12.00 | 14.65 | 14.86 | 15.71 |

**Window seed 24** (C = 12)

| Config | 0.6C | 0.8C | 1.0C | 1.2C | 1.5C |
| --- | --- | --- | --- | --- | --- |
| a0 | 7.20 | 9.48 | 10.41 | 7.92 | 4.37 |
| a | 7.19 | 9.50 | 10.46 | 7.56 | 4.19 |
| b-r80 | 7.19 | 9.50 | 10.38 | 7.40 | 4.19 |
| b-r128 | 7.19 | 9.53 | 10.46 | 7.49 | 3.91 |
| b-r320 | 7.20 | 9.50 | 10.36 | 7.50 | 3.72 |
| b2-t5000 | 7.20 | 9.50 | 10.37 | 8.08 | 5.09 |
| b2-t20000 | 7.20 | 9.49 | 10.43 | 7.49 | 3.88 |
| b2-t80000 | 7.20 | 9.51 | 10.40 | 7.53 | 4.04 |
| c-q16 | 7.20 | 9.52 | 10.47 | 7.43 | 4.49 |
| c-q64 | 7.19 | 9.50 | 10.36 | 7.65 | 4.04 |
| c-q256 | 7.20 | 9.52 | 10.35 | 7.49 | 3.99 |
| d-w32000 | 7.20 | 9.50 | 10.40 | 7.63 | 4.82 |
| d-w128000 | 7.20 | 9.50 | 10.35 | 7.57 | 4.04 |
| d-w512000 | 7.19 | 9.52 | 10.37 | 7.58 | 4.04 |
| e | 7.19 | 9.51 | 10.38 | 7.49 | 3.72 |
| f | 7.19 | 9.51 | 10.37 | 7.43 | 3.85 |

**Window seed 52** (C = 26)

| Config | 0.6C | 0.8C | 1.0C | 1.2C | 1.5C |
| --- | --- | --- | --- | --- | --- |
| a0 | 15.50 | 20.25 | 23.30 | 16.51 | 11.19 |
| a | 15.47 | 20.25 | 23.26 | 16.54 | 10.80 |
| b-r80 | 15.43 | 20.27 | 23.49 | 16.46 | 11.67 |
| b-r128 | 15.55 | 20.35 | 23.34 | 16.41 | 10.90 |
| b-r320 | 15.54 | 20.22 | 23.47 | 16.72 | 10.84 |
| b2-t5000 | 15.41 | 20.37 | 23.34 | 17.31 | 12.22 |
| b2-t20000 | 15.50 | 20.34 | 23.47 | 16.28 | 10.74 |
| b2-t80000 | 15.50 | 20.23 | 23.36 | 16.56 | 10.74 |
| c-q16 | 15.51 | 20.22 | 23.36 | 16.74 | 11.38 |
| c-q64 | 15.48 | 20.35 | 23.11 | 16.59 | 10.64 |
| c-q256 | 15.54 | 20.30 | 23.00 | 15.97 | 10.90 |
| d-w32000 | 15.52 | 20.29 | 23.26 | 16.72 | 10.87 |
| d-w128000 | 15.51 | 20.20 | 23.04 | 16.51 | 10.64 |
| d-w512000 | 15.46 | 20.37 | 23.36 | 16.64 | 10.58 |
| e | 15.52 | 20.25 | 23.23 | 16.87 | 10.48 |
| f | 15.54 | 20.30 | 23.23 | 16.82 | 11.90 |

**Repeats.** Seed 21 at 1.2C (18 req/s) was run three times for every
config. The range is the spread of goodput over the three runs:

| Config | Goodput min – max | Range |
| --- | --- | --- |
| a0 | 18.00 – 18.00 | 0.00 |
| a | 14.62 – 14.70 | 0.08 |
| b-r80 | 14.76 – 14.79 | 0.02 |
| b-r128 | 14.61 – 14.64 | 0.03 |
| b-r320 | 14.64 – 14.72 | 0.08 |
| b2-t5000 | 14.99 – 15.12 | 0.13 |
| b2-t20000 | 14.48 – 14.73 | 0.25 |
| b2-t80000 | 14.59 – 14.67 | 0.08 |
| c-q16 | 14.76 – 14.80 | 0.03 |
| c-q64 | 14.48 – 14.73 | 0.25 |
| c-q256 | 14.46 – 14.70 | 0.24 |
| d-w32000 | 14.57 – 14.62 | 0.04 |
| d-w128000 | 15.07 – 15.12 | 0.06 |
| d-w512000 | 14.48 – 14.63 | 0.15 |
| e | 14.93 – 15.00 | 0.07 |
| f | 14.86 – 14.95 | 0.09 |

Only differences larger than these ranges are read as conclusions. The
repeats exist for this one window and rate. Elsewhere, a difference larger
than the widest range here (0.25 req/s) is at most a hint.

## Where the missed requests went (1.5C)

Missed deadlines are split into requests rejected at admission, requests that
expired in the worker's queue (timeout), and requests aborted because their
first token was late (execution_failed). For `b` and `b2`, the engine's HTTP
503 rejections are counted as rejected, not as execution_failed. "Over TPOT"
counts successes that got their first token in time but missed the TPOT SLO.
Engine max waiting is the highest `vllm:num_requests_waiting` sampled every
0.5 s during the run. The family rows show the variant with the best goodput
at that rate. Every config and rate is in `phase-c/analysis/tables.md`.

| Window | Config | Rejected | Expired | Aborted late | Total missed | Over TPOT | Engine max waiting |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 21 | a0 | 0 | 0 | 35 | 35 | 777 | 59 |
| 21 | a | 0 | 0 | 514 | 514 | 59 | 69 |
| 21 | b-r80 | 512 | 0 | 0 | 512 | 0 | 16 |
| 21 | b2-t5000 | 400 | 0 | 82 | 482 | 19 | 37 |
| 21 | c-q16 | 513 | 0 | 0 | 513 | 0 | 0 |
| 21 | d-w128000 | 432 | 10 | 33 | 475 | 16 | 0 |
| 21 | e | 486 | 0 | 0 | 486 | 0 | 0 |
| 21 | f | 406 | 17 | 50 | 473 | 12 | 0 |
| 24 | a0 | 0 | 0 | 172 | 172 | 741 | 40 |
| 24 | a | 0 | 0 | 255 | 255 | 670 | 43 |
| 24 | b-r80 | 93 | 0 | 0 | 93 | 832 | 16 |
| 24 | b2-t5000 | 94 | 0 | 0 | 94 | 771 | 9 |
| 24 | c-q16 | 92 | 0 | 0 | 92 | 813 | 3 (!) |
| 24 | d-w32000 | 67 | 0 | 14 | 81 | 802 | 3 (!) |
| 24 | e | 7 | 0 | 216 | 223 | 734 | 28 (!) |
| 24 | f | 29 | 0 | 139 | 168 | 780 | 16 (!) |
| 52 | a0 | 0 | 0 | 0 | 0 | 865 | 17 |
| 52 | a | 0 | 0 | 0 | 0 | 877 | 36 |
| 52 | b-r80 | 34 | 0 | 0 | 34 | 816 | 9 |
| 52 | b2-t5000 | 58 | 0 | 0 | 58 | 775 | 4 |
| 52 | c-q16 | 29 | 0 | 0 | 29 | 830 | 5 (!) |
| 52 | d-w32000 | 0 | 0 | 0 | 0 | 875 | 5 (!) |
| 52 | e | 0 | 0 | 0 | 0 | 887 | 5 (!) |
| 52 | f | 58 | 0 | 0 | 58 | 785 | 5 (!) |

(!) marks waiting requests inside the engine under a worker config, where the
worker keeps at most 64 requests in flight and the engine allows 64 running.
This happened in every worker run on seed 24 (40 of 40, up to 32 waiting) and
in 27 of 40 on seed 52 (up to 7), never on seed 21. The cause is not
established. The worker frees a slot as soon as it gives up on a request,
possibly before the engine has dropped it. Seeds 24 and 52 also have
the longer prompts. The engine preempted no request in any of the 272 runs.

## What the runs show

- **Up to 0.8C, every configuration is the same.** All requests meet the SLO on
  seed 21, and the configs are within 0.2 req/s of each other on seeds 24
  and 52.
- **On seed 21, capping the engine at 64 sequences costs the most.** `a0`
  (vLLM's default of 256 sequences) met every request at 1.2C in all three
  runs, 18.00 req/s. Every config with `--max-num-seqs 64` stayed between
  14.4 and 15.2. At 1.5C this reverses: `a0` falls to 11.13 because 777
  successes miss the TPOT SLO, while `a` holds 14.48. The 64 slots came from
  the seed 114 calibration, where p99 TPOT at 128 concurrent requests was
  54.5 ms, so they protect TPOT at the price of first-token delay on this
  window. C was measured with `a`, so C understates what `a0` sustains on
  seed 21.
- **Among the 64-sequence configs on seed 21, rejecting early beats aborting
  late.** At 1.2C, `d-w128000` (15.07–15.12), `b2-t5000` (14.99–15.12), `e`
  (14.93–15.00) and `f` (14.86–14.95) are all above `a` (14.62–14.70) by
  more than the repeat ranges. `c-q16` (14.76–14.80) and `b-r80`
  (14.76–14.79) are above it by less, but their ranges don't overlap
  with `a`'s either. Among the four, `d-w128000` is above `e` and `f` by
  0.07–0.12 beyond their ranges. `b2-t5000` overlaps `d-w128000` and `e`, and
  `e` (true output lengths) overlaps `f` (assumed 121). Most of the gain is in
  TPOT: `a` lets late requests run until their deadline, and their prefills
  slow the running ones (25 successes over TPOT at 1.2C). `e` rejects about
  the same number at admission and has none over TPOT.
- **On seeds 24 and 52, the misses are TPOT misses.** Above 1.0C, about
  520–890 successes per run miss the 50 ms TPOT SLO. A first-token deadline
  does not act on that. Several configs come out ahead of `a` on one window
  or rate but not the other: `f` +1.10 and `b-r80` +0.87 on seed 52 at
  1.5C, `d-w32000` +0.63 on seed 24 at 1.5C. Only `b2-t5000`, the engine's
  queued-token limit, is the best config at both 1.2C and 1.5C on both
  windows: 8.08 and 5.09 on seed 24 against `a`'s 7.56 and 4.19, and 17.31
  and 12.22 on seed 52 against 16.54 and 10.80. These two windows have no
  repeats, so this is a hint that is consistent across them, not a measured
  conclusion.
- **Larger queues act like no queue.** `c-q256`, `d-w512000` and `b-r320`
  stay within about 0.5 req/s of `a` at every rate on every window. They
  rarely reject. Their requests wait until the deadline instead, just as
  they wait inside the engine under `a`.

## Client vs engine timing

At the highest passthrough rate of the main run (seed 52, 31.2 req/s), the
client's TTFT and TPOT are set against vLLM's own histograms
(`vllm:time_to_first_token_seconds`,
`vllm:request_time_per_output_token_seconds`) as the share of requests at or
below each bucket bound (`phase-c/analysis/client_vs_engine.txt`). Both
sides count 1213 requests. TPOT shares agree within 1 percentage point at
every bound. Client TTFT shares are 2–10 points lower at 60–250 ms. The
largest gap is 10 points, for `a` at the 80 ms bound, where the distribution
is steepest. That is a shift of about 10 ms: the client measures from the
scheduled arrival and includes the time spent in the worker and on the
network. At the 2 s TTFT bound and the 50 ms TPOT bound, the client and the
engine agree within 0.5 points. At the pilot's 39 req/s, which is in the
same file, client TTFT shares are 1–5 points lower. TPOT shares agree within
0.5 points except at the 150 ms bound for `a` (4.8 points), where both shares
are far above the 50 ms SLO.

## Limits

- The TTFT fit error at the chosen 64 slots is 17%, under the 25% threshold;
  slot time is 4.6%. At 128 slots, TTFT error reaches 39%.
- The slot count comes from one window (seed 114). Seed 21 shows it is not
  the best engine setting for every window.
- vLLM's histogram buckets are coarse (TTFT bounds include 40, 60, 80, 100,
  250 and 500 ms), so the `engine_*_p50/p95/p99_ms` columns are interpolated
  within buckets. Engine queue time p50 of 150 ms on many rows is the middle
  of a bucket, not a measurement.
- The `max_queued_work_ms` column reads 1000 on every non-`d` row. That is the
  argument's default, and only the work-capped policy reads it.
- The client's TTFT includes the time the outcome takes to reach it, about
  10 ms here (see above).
- The windows are the first three seeds with at least 1000 valid requests. The
  seed 0 window used by the first calibration had 68% failed rows and is not
  among them.
- Per-request timing files carry `.partial` in their names, because the
  driver writes each CSV under a temporary name until it is complete.
