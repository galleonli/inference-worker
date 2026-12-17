# inference-worker

A model-serving worker that makes its admission decisions explicit and its load
observable.

A worker is one process that owns one model executor. It decides whether to
accept each request, keeps accepted requests in a bounded queue, runs up to a
fixed number of them at once, and reports its load to callers. This repository
contains the worker, its gRPC interface, an open-loop replay client for
measuring it, and a script that compares admission policies on arrivals taken
from a real LLM serving trace.

## Results

SLO goodput is the number of requests per second that finish on time: the
first token within 2 s (TTFT) and the later tokens at most 50 ms apart on
average (TPOT). C is the reference arrival rate set for each segment of the
arrival trace, so 1.5C replays that segment 1.5 times as fast.

- On one RTX 4090 (vLLM 0.34.0, Qwen2.5-7B-Instruct, BurstGPT arrivals at
  1.5C), SLO goodput on three trace segments was 12.52, 4.60 and 12.09 req/s
  with the default engine, 19.41, 13.09 and 29.29 with only the engine's
  per-step token budget changed, and 20.64, 16.24 and 36.01 with the
  calibrated token-budget admission added. That is 1.6 to 3.5 times the
  default engine, most of it from the per-step budget.
  ([round 3](bench/results/2026-12-01-rtx4090-round3/))
- An engine step's time is set mostly by the prompt tokens it processes.
  With one request generating, a step without prompt tokens took 15.9 ms and
  one with 1536 prompt tokens took 142.8 ms. From 1 to 128 requests
  generating at once, a step without prompt tokens went only from 15.9 ms to
  20.0 ms. ([round 4](bench/results/2026-12-14-rtx4090-round4/))
- With four replicas behind the router, using load snapshots 1 s or 5 s old
  and not counting the router's own sends lowered SLO goodput by 17.9% to
  53.0%. Counting them brought it within 1.0% of polling every 50 ms.
  Counting by time and by sequence number differed by at most 0.7%, so on
  one machine the sequence rule gave no measurable benefit.
  ([round 5b](bench/results/2026-12-15-4xrtx4090-round5b/))
- Without any traffic bypassing the router, the four strategies, round_robin
  included, were within 1.7% of each other. When about one request in ten,
  drawn from the middle half of each segment, went straight to replica 0
  without passing the router, least_pending at 50 ms polls met the SLOs for
  82.5%, 94.0% and 100% of those requests, against 49.5%, 79.0% and 87.6% for
  round_robin. local_count, which never polls and counts only the router's
  own requests in flight, reached 53.5%, 84.4% and 100%. Overall SLO goodput
  rose only 1.9% to 2.4%, because the routed requests did about equally well
  under every strategy. ([round 6](bench/results/2026-12-17-4xrtx4090-round6/))
- The simulator predicted SLO goodput within 3.2% for the per-step budget
  B* with admission, and was off by up to 38.4% for the default engine and
  for twice the budget. ([round 4](bench/results/2026-12-14-rtx4090-round4/))

All of this is one model on one GPU type in one machine, and no two prompts
share a prefix, so prefix caching never helps.

![SLO goodput: one GPU with and without the per-step budget and admission
control, and four GPUs with 5 s load polls under each way of counting the
router's own sends](docs/figures/results.png)

The figure is drawn by `bench/plot_results.py` from the two result tables it
names. The right panel uses 40-minute trace segments and the left one
10-minute segments.

![Requests per replica in groups of 40 over one round 5b run with 5 s load
polls, without and with counting the router's own sends](docs/figures/herd.png)

Without counting its own sends, the router sent all 719 shaded requests to
replica 3, which rejected 441 of them; counting them, it spread the same
requests over the four replicas (181, 174, 160 and 204) and all of them
finished on time.

## What the worker does

- **Execution slots.** `N` slots (default 1), each served by its own executor
  thread. An accepted request reserves a free slot or waits in the queue, and
  a freed slot is refilled from the queue at once.
- **Bounded admission through a policy.** The admission policy decides which
  requests are accepted and which queued request takes a freed slot. Four are
  included, and each rejects with `OVERLOADED` once `Q` requests wait:
  bounded FIFO (the default), work-capped FIFO (also bounds the queued
  estimated work), deadline-aware (also accepts only if an
  earliest-deadline-first plan keeps every queued request and the new one
  within their deadlines, otherwise `DEADLINE_INFEASIBLE`), and token-budget,
  for `llm-v1` only (also accepts only if an engine that runs a fixed number of
  tokens per step can prefill the new prompt by its deadline, optionally
  correcting its predictions by the waits it observes). At most `N + Q`
  requests are active. See [docs/design.md](docs/design.md).
- **Deadlines.** Every request carries a remaining time budget, which ends
  when its first output is due. A request whose deadline passes before it
  starts is never executed.
- **Cancellation.** A request cancelled before it starts leaves the queue. Once
  execution has started, the slot stays occupied until the computation ends.
- **Duplicate handling.** A repeated attempt ID returns the original receipt,
  and the retained result if the attempt already finished. It never causes a
  second execution. Reusing an attempt ID with different content is rejected.
- **Bounded metadata.** Finished and cancelled attempts are retained for a
  configurable interval (default 60 s) and the record table is capped
  (default 1024). Queued and running attempts are never evicted.
- **Ordered load evidence.** Admission, start, finish, cancellation, and
  snapshot sampling are serialized by one lock and numbered by one counter,
  `state_seq`. A caller receives a receipt with `admission_seq` when its
  request is admitted, and can poll a snapshot with `state_seq`, the number of
  held slots, queue length, queued work, and remaining running work summed
  over the slots. Because both numbers come from the
  same counter, a caller can tell whether a snapshot already includes one of
  its own admissions (`admission_seq <= state_seq`) and avoid counting that
  request twice when it estimates the worker's load.

The executor is a callable `execute(attempt) -> bytes`. Two artifacts are served:

- `synthetic-v1`: the executor sleeps for the duration named in the request
  and echoes the payload, so admission, queueing, and timing behavior can be
  tested deterministically without a model.
- `llm-v1`, when the worker is started with an engine: the payload is
  `{"prompt_tokens": int, "output_tokens": int}`, and the executor streams it
  from a separate `vllm serve` process over `/v1/completions`. It sends a
  prompt of exactly `prompt_tokens` token IDs and asks for exactly
  `output_tokens` tokens (`max_tokens = min_tokens`, `ignore_eos`). The result
  is JSON with the time to the first token, the time of the last token, and
  the number of tokens generated. The deadline is the first-token deadline:
  the executor closes the connection if no token has arrived by then, or when
  the RPC ends. The worker estimates each request with a latency model,
  `a * prompt_tokens + b` to the first token plus `c` per further token.

## Layout

- `src/worker/` is the worker: the admission state machine and its policies, the executors, the `vllm serve` client, and the gRPC server and a small client.
- `src/router/` chooses a replica for each request from polled snapshots and the router's own unacknowledged sends.
- `proto/worker.proto` defines the `WorkerService` interface.
- `bench/` has the open-loop replay clients, the BurstGPT schedule builder, the calibration and step-model scripts, and a step-by-step simulator of vLLM's scheduler.
- `bench/results/` has one directory per measurement round, each with its own README.
- `tests/` has unit tests and tests over real localhost gRPC connections.

[docs/design.md](docs/design.md) covers the record lifecycle, invariants, sequence numbers, policy rules and routing. [docs/usage.md](docs/usage.md) covers setup, server options, tests and the commands for every benchmark.

## Quick start

Python 3.10 or later:

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r src/worker/requirements.txt
sh scripts/gen_proto.sh
.venv/bin/python -m src.worker.server --address 127.0.0.1:50051 --worker-id worker-1 --session 1
```

In another terminal, `.venv/bin/python -m src.worker.client --address 127.0.0.1:50051 --work-ms 10 --text hello` sends one synthetic request and prints its admission, its outcome and a load snapshot.

## Measurement rounds

Each round's directory under `bench/results/` has its own README with the criteria written before the runs, the verdicts, and what is still unexplained.

| round | what was measured | result |
|---|---|---|
| [1](bench/results/2026-11-30-rtx4090/) | calibration, the worker's overhead, and sixteen admission configurations on three trace segments, one RTX 4090 | Up to 0.8C every configuration performs the same. Above 1.0C most misses on two segments are TPOT misses, which a first-token deadline does not act on. |
| [2](bench/results/2026-12-01-rtx4090-round2/) | the engine step model, a per-step token budget B* derived from it, and the token-budget policy, with predictions written before the runs | With B* no success went over the TPOT SLO on those two segments at 1.2C, and the best B* configuration reached 2.0 to 4.5 times the default engine. Three of four criteria passed. |
| [3](bench/results/2026-12-01-rtx4090-round3/) | token-budget admission with online calibration, a capacity sweep from 0.6C to 1.5C | 1.6 to 3.5 times the default engine's SLO goodput at 1.5C, most of it from the per-step budget. |
| [4](bench/results/2026-12-14-rtx4090-round4/) | engine steps measured directly, a five-parameter cost model, the simulator checked against same-machine runs | Three of four criteria failed. The simulator is within 3.2% only for B* with admission. |
| [5](bench/results/2026-12-15-4xrtx4090-round5/) | four replicas behind the router: four strategies, stale load views, three accounting modes, 600 s trace segments | Four of five criteria passed and the simulator criterion failed. The segments were shorter than the planned 2400 s. |
| [5b](bench/results/2026-12-15-4xrtx4090-round5b/) | round 5 again with 2400 s segments | Four of five criteria passed. The simulator criterion failed again (mean error 3.4%, two runs off by about 15%). |
| [6](bench/results/2026-12-17-4xrtx4090-round6/) | four replicas with 20% of the middle half's requests bypassing the router to one replica, and `local_count`, which never polls | All five criteria passed. With the bypass, least_pending at 50 ms polls met the SLOs for 12 to 33 points more of the bypassed requests than round_robin, local_count for 4 to 12 points more. |

## License

Apache License 2.0. See [LICENSE](LICENSE).
