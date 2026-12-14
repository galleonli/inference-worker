# Round 5b: round 5 again, with 2400 s trace windows

Round 5 (`../2026-12-15-4xrtx4090-round5/`) built its workloads from 600 s
BurstGPT windows, so each run's arrivals lasted only 11 to 19 s. The brief
asked for 2400 s windows. This round repeats round 5 with
`duration_s = 2400.0` in `scripts/common5.py` and nothing else changed: the
same code, engine and worker configuration, rates, 54 runs, criteria and
judging rules. The step model and B* were measured again on this machine,
and the predictions were committed before the formal runs.

A 2400 s window is also picked by the seed, so the windows start at
different points of the trace than round 5's:

| window | requests | arrivals at 1.2x | arrivals at 1.5x |
|---|---|---|---|
| seed 21 | 7605 | 66.7 s (114 req/s) | 52.8 s (144 req/s) |
| seed 24 | 4270 | 68.4 s (62.4 req/s) | 52.3 s (81.6 req/s) |
| seed 52 | 3286 | 39.5 s (83.2 req/s) | 31.6 s (104 req/s) |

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

