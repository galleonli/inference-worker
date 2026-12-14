# Round 5: routing across four replicas, and how fresh the load view is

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

Copied unchanged. The configuration is not changed and no metric redefined
after the results are seen.

- R1：轮询间隔 50 ms、记账 seq 时，四种路由策略的 goodput 在每个点上相差不超过 3%（最高值和最低值之差除以最低值）。
- R2：记账 none 时，在同窗口、同为 1.2 倍负载下，和轮询间隔 50 ms、记账 seq 的 predicted_wait 比：轮询间隔 1 s 至少两个窗口低 8% 以上；5 s 至少两个窗口低 20% 以上。
- R3：记账 seq 时，1 s 和 5 s 在每个点上都和同窗口、同负载的 50 ms predicted_wait 相差 3% 以内。
- R4：记账 seq 和 time 在每个点上相差 2% 以内。
- R5：仿真预测的 goodput 在全部运行上平均误差不超过 5%，单点不超过 10%。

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
