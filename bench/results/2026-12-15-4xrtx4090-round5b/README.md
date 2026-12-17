# Round 5b: round 5 again, with 2400 s trace windows

Round 5 (`../2026-12-15-4xrtx4090-round5/`) built its workloads from 600 s
BurstGPT windows, so each run's arrivals lasted only 11 to 19 s. The plan
called for 2400 s windows. This round repeats round 5 with
`duration_s = 2400.0` in `scripts/common5.py` and nothing else changed: the
same code, engine and worker configuration, rates, 54 runs, criteria and
judging rules. The step model and B* were measured again, and the
predictions were committed before the formal runs.

The first machine rented for this round (Intel Xeon 8352V) could not finish
its first formal run: a poll of a busy worker took longer than the router's
1 s deadline. Nothing was changed in the code; the round moved to a machine
with an AMD CPU like round 5's, measured its step model, and committed new
predictions for it. `first-machine/README.md` has the details and the
diagnosis.

A 2400 s window is also picked by the seed, so the windows start at
different points of the trace than round 5's:

| window | requests | arrivals at 1.2x | arrivals at 1.5x |
|---|---|---|---|
| seed 21 | 7605 | 66.7 s (114 req/s) | 52.8 s (144 req/s) |
| seed 24 | 4270 | 68.4 s (62.4 req/s) | 52.3 s (81.6 req/s) |
| seed 52 | 3286 | 39.5 s (83.2 req/s) | 31.6 s (104 req/s) |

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
| R1 | **pass** | (max - min) / min of the four strategies: seed 21 0.9% (1.2x) and 2.3% (1.5x), seed 24 0.4% and 0.3%, seed 52 0.0% and 0.2% |
| R2 | **pass** | drop with none, 1 s: 24.5%, 20.4%, 17.9% (seeds 21, 24, 52), all three over 8%; 5 s: 53.0%, 48.4%, 44.6%, all three over 20% |
| R3 | **pass** | seq against the 50 ms baseline: at most 0.5% at 1 s and 1.0% at 5 s |
| R4 | **pass** | \|time - seq\| / min: at most 0.7% (seed 21, 1 s) |
| R5 | **fail** | mean \|goodput error\| 3.4% over the 54 runs (limit 5%), but none with 5 s polls was off by +14.8% (seed 21) and +14.2% (seed 52); limit 10% |

No run had a p99 send lateness over 5 ms. The configuration was not changed
and nothing was rerun after the results were seen. `analysis/verdicts.md`
is `scripts/analyze5.py`'s own output.

## Against round 5 (600 s windows)

| | round 5, 600 s | round 5b, 2400 s |
|---|---|---|
| requests per window (seeds 21, 24, 52) | 1607, 1206, 1213 | 7605, 4270, 3286 |
| arrivals per run | 11 to 19 s | 32 to 68 s |
| machine | AMD Eng Sample, 256 CPUs, driver 610.57.04 | AMD Eng Sample, 192 CPUs, driver 580.178.04 |
| B* | 325 | 319 |
| R1, largest spread | pass, 1.3% | pass, 2.3% |
| R2, drop at 1 s / 5 s | pass; 25.9, 25.2, -0.2% / 33.9, 53.2, 31.2% | pass; 24.5, 20.4, 17.9% / 53.0, 48.4, 44.6% |
| R3, largest offset | pass, 1.3% | pass, 1.0% |
| R4, largest gap | pass, 0.2% | pass, 0.7% |
| R5, mean / largest error | fail, 2.2% / +35.1% | fail, 3.4% / +14.8% |
| runs with p99 send lateness over 5 ms | 14 (largest 79.8 ms) | 0 (largest 2.96 ms) |

Goodput at the 50 ms seq points (mean over the four strategies, SLO share
in brackets):

| window | load | round 5, 600 s | round 5b, 2400 s |
|---|---|---|---|
| 21 | 1.2x | 114.00 (100.0%) | 98.49 (86.4%) |
| 21 | 1.5x | 128.36 (89.1%) | 97.61 (67.8%) |
| 24 | 1.2x | 62.27 (99.8%) | 60.79 (97.4%) |
| 24 | 1.5x | 73.15 (89.6%) | 71.01 (87.0%) |
| 52 | 1.2x | 82.93 (99.7%) | 83.20 (100.0%) |
| 52 | 1.5x | 104.00 (100.0%) | 103.94 (99.9%) |

The rates are the same, but a 2400 s window is a different stretch of the
trace with different request sizes, so the same rate is a different load.
Seed 21's 2400 s window is much heavier: already at 1.2x only 86% of its
requests met their SLOs, and 1.5x served fewer of them than 1.2x. Seeds 24
and 52 look much as before. The conclusions hold on the longer windows:
with fresh views the strategy hardly matters, stale views without
accounting lose 18-53%, and time or seq accounting removes that loss.

## Step model, B* and validation

| | round 5 | round 5b (GPU 0) | first machine (not used) |
|---|---|---|---|
| step_base | 15.35 ms | 15.21 ms | 15.33 ms |
| per decoding sequence | 0.0581 ms | 0.0602 ms | 0.0589 ms |
| per prefill token | 0.0910 ms | 0.0933 ms | 0.0899 ms |
| decode / prefill fit, mean abs. error | 4.2% / 4.4% | 4.6% / 4.5% (L = 128: -15.9%) | 4.0% / 7.4% (L = 128: -22%) |
| B* | 325 | **319** | 330 |
| validation on seed 114, p99 TPOT at 64 / 128 | 30.2 / 44.6 ms | 30.8 / 44.4 ms | 30.9 / 44.7 ms |
| corrected | no | no | no |

44.4 ms at 128 concurrent requests is within 50 ms, so B* stayed at 319.
All four engines ran `--max-num-batched-tokens 319` with the default
`--max-num-seqs` 256, and every worker `--tokens-per-step 319`.

## Results

Goodput is SLO goodput in req/s over the four replicas. A point with repeats
shows the mean, then each run. In brackets: SLO share and the imbalance of
accepted prompt tokens (largest replica over the mean). `analysis/tables.md`
has every run with its status counts, rejections, decision and send
lateness percentiles.

**Routing strategies** (seq accounting, 50 ms polls):

| window | load | round_robin | p2c | least_pending | predicted_wait | spread |
|---|---|---|---|---|---|---|
| 21 | 1.2x | 98.76 [86.6%, imb 1.01] | 98.32 [86.2%, imb 1.01] | 98.89 [86.7%, imb 1.00] | 98.01 [86.0%, imb 1.00] | 0.9% |
| 21 | 1.5x | 97.08 (97.76, 96.85, 96.62) [67.4%, imb 1.02] | 98.78 [68.6%, imb 1.02] | 99.33 [69.0%, imb 1.01] | 97.17 (97.02, 97.31, 97.17) [67.5%, imb 1.01] | 2.3% |
| 24 | 1.2x | 60.82 [97.5%, imb 1.02] | 60.66 [97.2%, imb 1.02] | 60.91 [97.6%, imb 1.01] | 60.75 [97.4%, imb 1.02] | 0.4% |
| 24 | 1.5x | 70.97 (70.84, 71.11, 70.96) [87.0%, imb 1.03] | 70.88 [86.9%, imb 1.02] | 71.07 [87.1%, imb 1.02] | 71.08 (71.22, 71.13, 70.88) [87.1%, imb 1.01] | 0.3% |
| 52 | 1.2x | 83.20 [100.0%, imb 1.01] | 83.20 [100.0%, imb 1.00] | 83.20 [100.0%, imb 1.01] | 83.20 [100.0%, imb 1.12] | 0.0% |
| 52 | 1.5x | 103.84 (103.84, 103.84, 103.84) [99.8%, imb 1.01] | 104.00 [100.0%, imb 1.03] | 104.00 [100.0%, imb 1.01] | 104.00 (104.00, 104.00, 104.00) [100.0%, imb 1.05] | 0.2% |

**Stale views** (predicted_wait at 1.2x; in brackets the change from the
50 ms seq baseline, rejections and imbalance):

| window | baseline (50 ms, seq) | poll | none | time | seq |
|---|---|---|---|---|---|
| 21 | 98.01 | 1 s | 74.02 (-24.5%; rej 2457, imb 1.32) | 98.23 (+0.2%; rej 932, imb 1.01) | 97.54 (-0.5%; rej 946, imb 1.01) |
| 21 | 98.01 | 5 s | 46.03 (-53.0%; rej 3959, imb 1.66) | 98.16 (+0.2%; rej 999, imb 1.01) | 97.92 (-0.1%; rej 992, imb 1.01) |
| 24 | 60.75 | 1 s | 48.34 (-20.4%; rej 962, imb 1.31) | 60.82 (+0.1%; rej 108, imb 1.02) | 60.87 (+0.2%; rej 105, imb 1.01) |
| 24 | 60.75 | 5 s | 31.38 (-48.4%; rej 2123, imb 1.86) | 60.30 (-0.7%; rej 144, imb 1.03) | 60.16 (-1.0%; rej 153, imb 1.01) |
| 52 | 83.20 | 1 s | 68.31 (-17.9%; rej 588, imb 1.34) | 83.20 (+0.0%; rej 0, imb 1.04) | 83.20 (+0.0%; rej 0, imb 1.04) |
| 52 | 83.20 | 5 s | 46.13 (-44.6%; rej 1464, imb 1.68) | 83.20 (+0.0%; rej 0, imb 1.09) | 83.20 (+0.0%; rej 0, imb 1.06) |

## Send lateness and decisions

All 54 runs: send lateness p50 between 0.83 and 1.16 ms, p99 at most
2.96 ms, so **no run is over the 5 ms limit**. Round 5 had 14 such runs on a
different machine; whether the difference comes from the machine or from
anything else was not checked. Router decisions took 4-5 µs at p50 with
round_robin and 15-47 µs with the others; p99 was at most 139 µs
(predicted_wait with 5 s polls).

## Predictions against measurements

Mean |goodput error| 3.4% over 54 runs; 16 runs were within 1% and 18 were
over 5%.

- **Seed 21, every run: +5.0% to +14.8%.** The workers rejected 10-62% more
  requests than the simulation predicted (893 against 550 for round_robin
  at 1.2x) and, at 1.5x, more requests failed at the TTFT deadline (258 to
  479 per run, against 119 to 322 predicted). The simulated engine, built from
  round 4's engine cost, serves this heavy window faster than the real
  engines do; round 5 saw the same direction on seed 21 at 1.5x, and the
  longer window makes it larger.
- **none with 5 s polls: +14.8% (seed 21), +14.2% (seed 52).** As in
  round 5, which replica each herd lands on differs between the simulation
  and the run (seed 21 measured 548, 2758, 3761, 538 requests per replica;
  simulated 396, 3477, 375, 3357). With 2400 s windows there are 8 to 14
  polls per run instead of 3 or 4, and the errors are smaller than round 5's
  +35.1%, but still over 10%.
- Seed 24 was over-predicted by 1.1-4.0% throughout; seed 52 is within 1%
  except under none (-2.8% at 1 s, +14.2% at 5 s).

## What is not reliable or not explained

- **Seed 21's load.** The rates were set in the plan for 600 s
  windows; on this 2400 s window both 1.2x and 1.5x are deep overload, so
  R1 and R3 on seed 21 compare overloaded runs, and the simulator's error on
  this window dominates R5's mean.
- **The herd placement under none with 5 s polls** is still predicted
  poorly, for a reason not checked (round 5's README guesses the poll
  timing).
- **Seed 52 at 1.5x, round_robin, gave exactly 103.84 three times**: 5
  rejections each, the same five requests (the last ones of the window, all
  on one replica). Round robin sends every request to the same replica in
  each run, and here the workers decided the same way each time.
- **The first machine.** Its workers could not answer polls within 1 s
  under seed 21's load (`first-machine/`). On the second machine no poll
  failed, but how close the polls came to the deadline was not measured.
- The machine differs from round 5's (driver, CPU count, B* 319 against
  325), so the comparison with round 5 mixes the window change with a
  machine change.

## Cost

| machine | time | billed |
|---|---|---|
| first, instance 65914148 (Xeon 8352V, $1.76/h) | 23:14 to 23:42 UTC | $0.65 |
| second, instance 65917427 (AMD, $2.35/h) | 23:42 to 00:56 UTC | $3.03 |
| total | | **$3.69** |

Both instances were destroyed after their files were copied back.

## Files

| path | contents |
|---|---|
| `manifest.json` | machine, GPUs and driver, software, step model, B* and its validation, prediction commit, run times, cost; and the first machine |
| `machine/` | `nvidia-smi` and `lscpu` output of the second machine |
| `step-model/` | `step_model.json` and its log |
| `validate-b319/` | validation on seed 114 and the phase 1 log |
| `predictions/` | `predictions.csv` and the simulated summaries, committed in d0eea66 before the formal runs |
| `runs/` | per run: the routed replay's summary (`.json`) and per-request timings (`-requests.csv`) |
| `analysis/` | `runs.csv` (measured against predicted, per run), `verdicts.md`, `tables.md` |
| `engine-logs/` | vLLM logs, gzipped |
| `first-machine/` | the abandoned machine: its step model, B* validation, predictions (8a14597), the failed run's log and the diagnosis |
| `scripts/` | round 5's scripts with `duration_s` 2400.0 in `common5.py` |
| `round5.log` | the driver's output |

Workload files are left out; `scripts/common5.py` rebuilds them from
`data/BurstGPT_1.csv`, and every run's summary records its workload's
SHA256, which `analyze5.py` checks against the prediction's.
