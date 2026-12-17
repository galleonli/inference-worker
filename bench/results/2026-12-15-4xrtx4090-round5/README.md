# Round 5: routing across four replicas, and how fresh the load view is

This run used 600 s windows, shorter than the planned 2400 s. The rerun with 2400 s windows is in [round 5b](../2026-12-15-4xrtx4090-round5b/).

Qwen2.5-7B-Instruct on four RTX 4090s in one machine, one vLLM 0.34.0 engine
per GPU, each behind its own token-budget worker with calibration. A router
in the client (`src/router/router.py`) picks a replica for every request from
polled worker snapshots and, depending on the accounting rule, its own
recent sends. This round asks two things: with fresh load information, how
much do routing strategies differ; and how much does stale information cost,
and does counting the router's own sends remove that cost.

The criteria and the rules for judging them below were committed before any
run on the GPU machine.

## Pre-registered criteria

Written before the runs. The configuration is not changed and no metric redefined
after the results are seen.

- R1: with 50 ms polls and seq accounting, the four routing strategies' goodput differs by at most 3% at every point ((max - min) / min).
- R2: with no accounting, in the same window at 1.2 times load, compared with predicted_wait at 50 ms polls and seq accounting, 1 s polls are more than 8% lower in at least two windows, and 5 s polls more than 20% lower in at least two windows.
- R3: with seq accounting, 1 s and 5 s polls are within 3% of predicted_wait at 50 ms in the same window and load, at every point.
- R4: seq and time accounting are within 2% of each other at every point.
- R5: the simulator's predicted goodput has a mean error of at most 5% over all runs, and at most 10% at any point.

## Judging rules

Fixed in `scripts/analyze5.py` before the runs:

- Goodput is SLO goodput: requests per second of the window that succeeded
  with TTFT at most 2 s and TPOT at most 50 ms.
- A point is a window and a load (and, for R2 to R4, a poll interval). Its
  goodput is the mean over its runs: three runs for round_robin and
  predicted_wait at 1.5x (the first and two repeats), one run elsewhere.
- The baseline for R2 and R3 is predicted_wait with seq accounting and 50 ms
  polls at the same window and 1.2x load.
- R1: at each of the six (window, load) points, (max - min) / min over the
  four strategies, with seq accounting and 50 ms polls.
- R2: drop = (baseline - goodput) / baseline with none accounting.
- R3: |goodput - baseline| / baseline with seq accounting, at 1 s and 5 s.
- R4: |time - seq| / min(time, seq), at 1 s and 5 s, each window, 1.2x.
- R5: per run, error = (predicted - measured) / measured goodput; the mean of
  |error| over all 54 runs, and the largest.

## Verdicts

| criterion | result | measured |
|---|---|---|
| R1 | **pass** | (max - min) / min of the four strategies: seed 21 0.0% (1.2x) and 0.5% (1.5x), seed 24 0.8% and 0.6%, seed 52 1.3% and 0.0% |
| R2 | **pass** | drop with none, 1 s: 25.9%, 25.2%, -0.2% (seeds 21, 24, 52), two windows over 8%; 5 s: 33.9%, 53.2%, 31.2%, all three over 20% |
| R3 | **pass** | seq against the 50 ms baseline: 0.0%, 0.2%, 1.3% at 1 s and the same at 5 s |
| R4 | **pass** | \|time - seq\| / min: at most 0.2% (seed 24, 5 s) |
| R5 | **fail** | mean \|goodput error\| 2.2% over the 54 runs (limit 5%), but none with 5 s polls was off by +22.5% (seed 21) and +35.1% (seed 24); limit 10% |

The configuration was not changed and nothing was rerun after the results
were seen. `analysis/verdicts.md` is `scripts/analyze5.py`'s own output.

## Client overhead check

Before renting: `scripts/overhead5.py` ran four `bench/fake_engine.py`
engines and four token-budget workers on a 12-core Apple M4 Pro, and
replayed window seed 21 at 150 req/s (above the heaviest formal run, 144
req/s) through one client with predicted_wait, seq accounting and 50 ms
polls. All 1607 requests succeeded.

| run | send lateness p50 | p99 | decision p50 | p99 | max |
|---|---|---|---|---|---|
| 1 | 1.20 ms | 2.12 ms | 9.0 µs | 46.0 µs | 216 µs |
| 2 | 1.19 ms | 2.38 ms | 8.1 µs | 44.4 µs | 763 µs |

p99 stayed under the 5 ms limit. On the GPU machine the client shares the
CPU with four engines instead of four fake ones, so every formal run reports
its own lateness too.

## Step model, B* and validation

Measured on GPU 0 alone, the engine on its default flags, as in rounds 3 and
4. The other three GPUs ran the same B*.

| | round 4 (one 4090) | round 5 (GPU 0 of four) |
|---|---|---|
| step_base | 15.32 ms | 15.35 ms |
| per decoding sequence | 0.0569 ms | 0.0581 ms |
| per prefill token | 0.0911 ms | 0.0910 ms |
| decode / prefill fit, mean abs. error | 3.7% / 4.1% | 4.2% / 4.4% (L = 128: -15.3%) |
| B* | 325 | **325** |
| validation on seed 114, p99 TPOT at 64 / 128 | 29.9 / 43.8 ms | 30.2 / 44.6 ms |
| corrected | no | no |

B* = floor((0.9 x 50 ms - step_base) / per-token cost). 44.6 ms at 128
concurrent requests is within 50 ms, so B* stayed at 325. All four engines
ran `--max-num-batched-tokens 325` with the default `--max-num-seqs` 256,
and every worker `--tokens-per-step 325`.

## Results

Goodput is SLO goodput in req/s over the four replicas. A point with repeats
shows the mean, then each run. In brackets: SLO share and the imbalance of
accepted prompt tokens (largest replica over the mean). Per-request CSVs and
summaries for every run are in `runs/`; `analysis/tables.md` has every run.

**Routing strategies** (seq accounting, 50 ms polls):

| window | load | round_robin | p2c | least_pending | predicted_wait | spread |
|---|---|---|---|---|---|---|
| 21 | 1.2x | 114.00 [100.0%, imb 1.01] | 114.00 [100.0%, imb 1.01] | 114.00 [100.0%, imb 1.01] | 114.00 [100.0%, imb 1.02] | 0.0% |
| 21 | 1.5x | 128.50 (128.32, 128.68, 128.50) [89.2%, imb 1.01] | 127.96 [88.9%, imb 1.01] | 127.87 [88.8%, imb 1.01] | 128.53 (128.59, 128.50, 128.50) [89.3%, imb 1.02] | 0.5% |
| 24 | 1.2x | 61.93 [99.3%, imb 1.01] | 62.40 [100.0%, imb 1.01] | 62.35 [99.9%, imb 1.02] | 62.40 [100.0%, imb 1.04] | 0.8% |
| 24 | 1.5x | 73.01 (73.01, 73.01, 73.01) [89.5%, imb 1.01] | 73.41 [90.0%, imb 1.01] | 73.35 [89.9%, imb 1.01] | 73.14 (73.14, 73.07, 73.21) [89.6%, imb 1.02] | 0.6% |
| 52 | 1.2x | 83.20 [100.0%, imb 1.02] | 83.20 [100.0%, imb 1.02] | 83.20 [100.0%, imb 1.01] | 82.10 [98.7%, imb 1.15] | 1.3% |
| 52 | 1.5x | 104.00 (104.00, 104.00, 104.00) [100.0%, imb 1.02] | 104.00 [100.0%, imb 1.02] | 104.00 [100.0%, imb 1.02] | 104.00 (104.00, 104.00, 104.00) [100.0%, imb 1.07] | 0.0% |

At 1.2x nearly every request met its SLOs under every strategy. At 1.5x seeds
21 and 24 are overloaded (about 89% SLO share), and the four strategies still
land within 0.6% of each other; on seed 52 even 1.5x fits. The workers'
admission does the work: an overloaded replica rejects what it cannot serve
in time, whichever way requests were spread. Load-aware strategies did not
spread prompt tokens more evenly than round_robin; predicted_wait spread them
least evenly (imbalance up to 1.15).

**Stale views** (predicted_wait at 1.2x; in brackets the change from the
50 ms seq baseline, rejections and imbalance):

| window | baseline (50 ms, seq) | poll | none | time | seq |
|---|---|---|---|---|---|
| 21 | 114.00 | 1 s | 84.42 (-25.9%; rej 272, imb 1.27) | 114.00 (+0.0%; rej 0, imb 1.03) | 114.00 (+0.0%; rej 0, imb 1.02) |
| 21 | 114.00 | 5 s | 75.41 (-33.9%; rej 431, imb 1.43) | 114.00 (+0.0%; rej 0, imb 1.02) | 114.00 (+0.0%; rej 0, imb 1.01) |
| 24 | 62.40 | 1 s | 46.67 (-25.2%; rej 304, imb 1.39) | 62.35 (-0.1%; rej 0, imb 1.03) | 62.30 (-0.2%; rej 1, imb 1.03) |
| 24 | 62.40 | 5 s | 29.18 (-53.2%; rej 642, imb 2.00) | 62.35 (-0.1%; rej 1, imb 1.03) | 62.24 (-0.2%; rej 3, imb 1.03) |
| 52 | 82.10 | 1 s | 82.24 (+0.2%; rej 14, imb 1.53) | 83.20 (+1.3%; rej 0, imb 1.04) | 83.20 (+1.3%; rej 0, imb 1.11) |
| 52 | 82.10 | 5 s | 56.45 (-31.2%; rej 390, imb 1.67) | 83.20 (+1.3%; rej 0, imb 1.16) | 83.20 (+1.3%; rej 0, imb 1.21) |

Without accounting, every request between two polls goes to the replica that
looked lightest at the last poll, and its worker rejects most of the herd:
on seeds 21 and 24 imbalance rises to 1.27-2.00 and rejections to 272-642. With time or seq
accounting the router's own sends spread the herd, and 1 s and 5 s polls
lose nothing measurable against 50 ms. Seed 52 at 1 s lost nothing even
without accounting (the simulation predicted a 1.3% loss), though its herds
show in the imbalance (1.53); its requests are short, 11 output tokens on
average, which may be why a 1 s herd costs nothing there. This was not
checked further.

## Send lateness

All 54 runs, p50 between 0.88 and 1.28 ms. **14 runs had a p99 over 5 ms**
(the client and the four engines share one machine):

| run | p99 send lateness |
|---|---|
| seed21-x1.2-predicted_wait-none-poll1000 | 79.8 ms |
| seed52-x1.2-predicted_wait-seq-poll50 | 42.0 ms |
| seed24-x1.5-least_pending-seq-poll50 | 37.2 ms |
| seed24-x1.2-predicted_wait-seq-poll1000 | 19.5 ms |
| seed52-x1.5-round_robin-seq-poll50 | 17.0 ms |
| seed21-x1.5-predicted_wait-seq-poll50-r1 | 10.1 ms |
| seed24-x1.5-predicted_wait-seq-poll50 | 8.3 ms |
| seed21-x1.5-least_pending-seq-poll50 | 8.1 ms |
| seed24-x1.5-round_robin-seq-poll50-r1 | 7.7 ms |
| seed24-x1.2-predicted_wait-seq-poll50 | 7.4 ms |
| seed21-x1.2-predicted_wait-seq-poll5000 | 6.5 ms |
| seed21-x1.5-p2c-seq-poll50 | 5.9 ms |
| seed21-x1.2-predicted_wait-seq-poll50 | 5.01 ms |
| seed24-x1.2-round_robin-seq-poll50 | 5.004 ms |

Over all runs, 563 of 72,468 sends (0.8%) were more than 5 ms late. They come
in bursts: during one stall every send of the next 10-170 ms goes out late
together (the worst, 171 ms, in seed21-x1.2-predicted_wait-none-poll1000).
The cause was not found; candidates are CPU contention with the engines and
workers, Python garbage collection, and the router lock while the polling
thread applies snapshots. Router decisions themselves took 4-63 µs at p50
and up to 542 µs at p99 (predicted_wait, which includes waiting for the
lock). In seed52-x1.2-predicted_wait-seq-poll50, none of the 16 requests that
missed an SLO had been sent late.

## Predictions against measurements

Mean |goodput error| 2.2% over 54 runs; 33 runs were within 1%. The errors that matter:

- **seed 21 at 1.5x, all 12 runs: +4.3% to +5.3%.** The engines gave up
  95-102 requests at the TTFT deadline; the simulation predicted 52. The
  simulated engine is too fast under deep overload on this window, as round 4
  found for seed 21 at 1.5C.
- **none with 5 s polls: +22.5% (seed 21), +35.1% (seed 24), +1.2% (seed
  52).** A 12-19 s window has only three or four herds, and which replica
  each lands on decides the result. Measured requests per replica on seed 24
  were 50, 741, 377 and 38; simulated, 158, 740, 170 and 138. The simulated
  polls fall at exact multiples of 5 s after the first arrival; the real
  router polls 5 s after `start()`, which precedes the first arrival by the
  connection setup, and each poll round takes time. This is the likely
  reason the herds differ, but it was not checked.
- Rejections at 1.5x were 8-35% above prediction on seeds 21 and 24.
  Imbalance was predicted within 0.1 except under none.

## What is not reliable or not explained

- **The send lateness bursts** above: their cause is unknown, and 14 of 54
  runs exceed the 5 ms limit at p99. No run was repeated because of it.
- **The seed 52 baseline.** predicted_wait at 1.2x with 50 ms polls had 16
  successes over the TPOT SLO (goodput 82.10); every other run at that point,
  including predicted_wait with 1 s and 5 s polls, had none (83.20). It is a
  single run with the highest imbalance at that point (1.15). Because it is
  the baseline for R2 and R3, seed 52's numbers there are offset by +1.3%.
- **R5's misses under none** (previous section): the explanation by poll
  timing is a guess.
- **Repeats of round_robin on seed 24 at 1.5x gave exactly 73.01 three
  times**: 1079 successes and 127 rejections each. Round robin sends every
  request to the same replica in every run, yet 130 and 134 requests ended
  differently from the first run. That the totals still match exactly is
  not explained.
- The engine log of the B* validation on GPU 0 was overwritten by the log of
  the four-engine start under the same label; `validate-b325/validate.log`
  and `phase1.log` keep the validation's own output.
- The 1.2x and 1.5x loads were fixed in the plan, at 1.2x most
  points have no overload at all, so R1 and R3 there compare runs in which
  nearly every request succeeded.

## Files

| path | contents |
|---|---|
| `manifest.json` | machine, GPUs and driver, software, step model, B* and its validation, prediction commit, run times, cost |
| `step-model/` | `step_model.json` and its log |
| `validate-b325/` | validation on seed 114 and the phase 1 log |
| `predictions/` | `predictions.csv` and the simulated summaries, committed in bd5283f before the formal runs |
| `runs/` | per run: the routed replay's summary (`.json`) and per-request timings (`-requests.csv`) |
| `analysis/` | `runs.csv` (measured against predicted, per run), `verdicts.md`, `tables.md` |
| `client-overhead/` | the two local overhead check runs |
| `engine-logs/` | vLLM logs, gzipped |
| `scripts/` | `round5.py` (driver), `common5.py`, `predict5.py`, `analyze5.py`, `tables5.py`, `overhead5.py`, `phase1.sh`, `start_engines.sh` |
| `round5.log` | the driver's output |

Workload files are left out; `scripts/common5.py` rebuilds them byte for
byte from `data/BurstGPT_1.csv`, and every run's summary records its
workload's SHA256, which `analyze5.py` checks against the prediction's.
