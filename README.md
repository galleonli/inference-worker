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
  one with 1536 prompt tokens took 142.8 ms; from 1 to 128 requests
  generating at once, a step without prompt tokens went only from 15.9 ms to
  20.0 ms. ([round 4](bench/results/2026-12-14-rtx4090-round4/))
- With four replicas behind the router, using load snapshots 1 s or 5 s old
  and not counting the router's own sends lowered SLO goodput by 17.9% to
  53.0%. Counting them brought it within 1.0% of polling every 50 ms.
  Counting by time and by sequence number differed by at most 0.7%, so on
  one machine the sequence rule gave no measurable benefit.
  ([round 5b](bench/results/2026-12-15-4xrtx4090-round5b/))
- The simulator predicted SLO goodput within 3.2% for the per-step budget
  B* with admission, and was off by up to 38.4% for the default engine and
  for twice the budget. ([round 4](bench/results/2026-12-14-rtx4090-round4/))

All of this is one model on one GPU type in one machine, and no two prompts
share a prefix, so prefix caching never helps.

![SLO goodput: one GPU with and without the per-step budget and admission
control, and four GPUs with 5 s load polls under each way of counting the
router's own sends](docs/figures/results.png)

The figure is drawn by `bench/plot_results.py` from the two result tables it
names; the right panel uses 40-minute trace segments, the left 10-minute
ones.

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

| Path | Contents |
| --- | --- |
| `src/worker/state.py` | Admission, queue, slots, cancellation, retention, and snapshots. Standard library only. |
| `src/worker/policy.py` | Admission and queue-order policies: bounded FIFO, work-capped FIFO, deadline-aware, token-budget. |
| `src/worker/step_model.py` | How long one engine step takes, for the token-budget policy. |
| `src/worker/prediction_log.py` | The CSV log of the token-budget policy's predicted and actual waits. |
| `src/worker/executor.py` | Execution loop and the synthetic executor. |
| `src/worker/llm.py` | The `llm-v1` payload, result, and latency model. |
| `src/worker/engine.py` | Streaming client of `vllm serve` that executes `llm-v1` attempts. |
| `src/worker/server.py` | gRPC adapter: input validation, deadlines, streaming of admission and outcome. |
| `src/worker/client.py` | Sends one request and prints the events and a snapshot. |
| `src/router/router.py` | Chooses a replica for each request from polled snapshots and its own unacknowledged sends. |
| `proto/worker.proto` | The `WorkerService` interface. |
| `bench/synthetic/workload.py` | Generates a repeatable arrival schedule from a seed. |
| `bench/synthetic/replay.py` | Replays a schedule against one worker and records per-request results and periodic snapshots. |
| `bench/trace/burstgpt.py` | Builds a schedule from one window of a BurstGPT trace, rescaled to a target rate. |
| `bench/multi/replay.py` | Replays a schedule across several workers, each request routed by the router. |
| `bench/synthetic/compare_policies.py` | Replays the same schedules under each policy and writes a CSV summary. |
| `bench/synthetic/overhead.py` | Replays one llm-v1 schedule straight to the engine and through a passthrough worker, and compares TTFT and TPOT. |
| `bench/calibrate.py` | Fits the `llm-v1` latency model and picks the slot count on a real engine. |
| `bench/step_model.py` | Fits the engine step model and derives the token budget per step on a real engine. |
| `bench/step_cost.py` | Measures single engine steps on a real engine from the gaps between streamed tokens. |
| `bench/sim/engine_cost.py`, `bench/sim/fit_cost.py` | The engine cost model and its least-squares fit to the measured steps. |
| `bench/sim/engine.py`, `bench/sim/replay.py` | A step-by-step model of vLLM's scheduler, and a replay of a workload against it. |
| `bench/sim/routed.py` | The same replay across several simulated replicas, routed by the router's own views and strategies. |
| `bench/engine_metrics.py` | Reads vLLM's `/metrics` before and after a run and summarizes the difference. |
| `bench/fake_engine.py` | A stand-in for `vllm serve` that streams tokens at set latencies. |
| `bench/results/` | Measured results, one directory per machine and date, each with its own README. |
| `docs/design.md` | Record lifecycle, invariants, sequence numbers, policy rules, and routing. |
| `tests/worker/`, `tests/router/`, `tests/bench/` | Unit tests and tests over real localhost gRPC connections. |

## Setup

Python 3.10 or later. From the repository root:

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r src/worker/requirements.txt
sh scripts/gen_proto.sh
```

`scripts/gen_proto.sh` writes the protobuf and gRPC stubs to
`src/worker/generated/`. That directory is not committed.

## Run

```sh
.venv/bin/python -m src.worker.server --address 127.0.0.1:50051 --worker-id worker-1 --session 1
```

In another terminal:

```sh
.venv/bin/python -m src.worker.client --address 127.0.0.1:50051 --work-ms 10 --text hello
```

The client prints the admission event, the outcome event, and a snapshot.
Server options: `--slots` (default 1), `--policy` (`fifo`, `work-cap`,
`deadline`, or `token-budget`; default `fifo`), `--queue-capacity` (default 4;
the queue limit for every policy), `--max-queued-work-ms` (default 1000; the
extra work limit for `work-cap`), `--record-capacity` (default 1024),
`--retention-seconds` (default 60). `token-budget` also needs `--step-model`
(a JSON file from `bench/step_model.py`) and `--tokens-per-step` (the engine's
`--max-num-batched-tokens`), and serves only `llm-v1`: it rejects other
requests as `INVALID_INPUT`. With it, `--calibrate` turns on the correction
of predicted waits, and `--prediction-log` names a CSV file that gets one row
per accepted request with its predicted and actual wait. The RPC concurrency
limits are sized from `--slots` and the policy's queue limit, so the policy
always rejects before the transport does.

To serve `llm-v1`, add `--engine-url` (for example `http://127.0.0.1:8000`),
`--latency-model` (a JSON file with `prefill_ns_per_prompt_token`,
`prefill_base_ns`, and `ns_per_output_token`), and optionally `--model`
(default `Qwen/Qwen2.5-7B-Instruct`) and `--assumed-output-tokens`, which
makes every slot estimate use that fixed output length instead of the
request's. `bench/fake_engine.py` stands in for `vllm serve` without a GPU.

The request payload is UTF-8 JSON such as `{"work_ns":10000000,"text":"hello"}`.
`work_ns` is an integer from 0 to 5,000,000,000 and `text` is optional. Payloads
are limited to 64 KiB, IDs to 128 characters, and time budgets to 60 seconds.

## Test

```sh
.venv/bin/python -m unittest discover -s tests/worker -v
.venv/bin/python -m unittest discover -s tests/router -v
.venv/bin/python -m unittest discover -s tests/bench -v
```

`test_state.py`, `test_retention.py`, `test_slots.py`, and `test_policy.py`
exercise the state machine and policies directly; some of their tests and
`test_server.py`, `test_replay.py`, and `test_irregular_replay.py` start real
gRPC servers on localhost. `test_compare_policies.py` runs a small comparison
end to end.

## Replay a workload

```sh
.venv/bin/python -m bench.synthetic.workload --output /tmp/workload.json \
  --seed 1 --count 1000 --interval-ms 10 \
  --short-ms 10 --long-ms 100 --long-fraction 0.2 --timeout-ms 1000

.venv/bin/python -m src.worker.server --address 127.0.0.1:50051 --queue-capacity 4

.venv/bin/python -m bench.synthetic.replay \
  --workload /tmp/workload.json --output /tmp/results.json \
  --address 127.0.0.1:50051 --worker-id worker-1 --session 1 --poll-interval-ms 100
```

The replay client is open-loop: it sends each request at its scheduled arrival
time whether or not earlier requests have finished, so a slow worker cannot
slow down the arrival process that is measuring it.

A schedule may instead carry `window_ns`. Its arrivals may then be any
nondecreasing times inside the window, and goodput is measured over
`window_ns`.

## Compare policies on a BurstGPT trace

Download `data/BurstGPT_1.csv` from
[BurstGPT](https://github.com/HPMLL/BurstGPT) into `data/`, which is not
committed. Then:

```sh
.venv/bin/python -m bench.trace.burstgpt --trace data/BurstGPT_1.csv \
  --output /tmp/trace.json --start-s 50000 --duration-s 3600 --rate 5

.venv/bin/python -m bench.synthetic.compare_policies --trace data/BurstGPT_1.csv \
  --output /tmp/comparison.csv --rates 2 4 8 --seeds 1 2 --duration-s 600 \
  --slots 1 --queue-capacity 4 --max-queued-work-ms 1000
```

`burstgpt.py` keeps the arrival pattern of the chosen window and multiplies
every timestamp by one factor, so the requests arrive at `--rate` per second on
average and the bursts keep their shape. This is the RPS scaling of the
BurstGPT paper (Wang et al., "BurstGPT: A Real-world Workload Dataset to
Optimize LLM Serving Systems", [arXiv:2401.17644](https://arxiv.org/abs/2401.17644)).
The trace's timestamps have one-second resolution, so after scaling many
requests arrive at the same instant.

With `--artifact synthetic-v1` (the default), each request's work is
`prompt_tokens * ns_per_prompt_token + output_tokens * ns_per_output_token`,
capped at the synthetic executor's 5 s limit. The two costs are placeholders,
and both are written into the schedule.

With `--artifact llm-v1`, the token counts go to a real engine. Each request's
deadline is its first-token deadline, arrival plus `--ttft-slo-ms` (default
2000), and `--timeout-ms` (default 300000) bounds the whole request. Trace
rows with no output tokens are requests that failed in the trace, so they are
left out before the arrivals are scaled; the schedule records how many as
`failed_request_count`. Prompts are shortened so prompt plus output fits
`--max-model-len` (default 32768), and an empty prompt gets one token; the
count of such requests is written into the schedule as `adjusted_token_count`.

`compare_policies.py` writes one schedule per rate and seed next to the CSV,
with the seed choosing the trace window, and replays it under each
configuration in `--configs` against a fresh worker process. Rows for the same
rate and seed have the same `workload_sha256`. One column per request status
(`success`, `rejected`, `execution_failed`, `timeout`, `transport_error`, ...)
adds up to `request_count`; the script prints a warning for any row with
transport errors, because those requests never reached the policy and the row
cannot be compared. `--record-capacity` and `--retention-seconds` are passed to
each worker.

For `llm-v1`, start `vllm serve` first and pass its address:

```sh
.venv/bin/python -m bench.synthetic.compare_policies --trace data/BurstGPT_1.csv \
  --output /tmp/llm.csv --artifact llm-v1 --engine-url http://127.0.0.1:8000 \
  --latency-model latency.json --slots 16 --queue-capacity 32 \
  --configs passthrough fifo work-cap deadline deadline-assumed --assumed-output-tokens 200 \
  --rates 2 4 --seeds 1 --duration-s 600 --record-capacity 8192
```

Each row then adds the TTFT (from the scheduled arrival to the first token)
and TPOT (the mean gap between later tokens) percentiles, and four numbers
over the requests that met both SLOs, TTFT at most `--ttft-slo-ms` and TPOT
at most `--tpot-slo-ms` (default 50): their count, their share of all
requests (`slo_met_share`), and per second of the measurement window, their
number (`slo_goodput_per_second`) and their prompt and output tokens
(`slo_token_goodput_per_second`). The
client derives TTFT from the token times the worker reports, so it includes
the time the result takes to reach the client. `deadline-assumed` runs
DeadlineAware with `--assumed-output-tokens` in place of each request's output
length. `passthrough` is the baseline without worker-side queueing: the worker
gets one slot per request in the schedule and no queue, so every request goes
to the engine the moment it arrives and all waiting happens inside the engine.

Every configuration, `passthrough` included, gives up on a request whose first
token has not arrived by its deadline: the worker closes the engine connection
and the engine aborts the request. This has two consequences. First, the
passthrough baseline sheds load too: a request still waiting in the engine at
its deadline stops taking engine capacity, so the baseline is not an engine
whose queue grows without limit. Second, the TTFT percentiles cover only
successful requests, which all got their first token by the deadline, so they
are cut off at `--ttft-slo-ms` and cannot show how late the other requests
would have been. The main metric is therefore `slo_goodput_per_second`, read
together with the status counts.

To see what the worker itself adds, `overhead.py` replays one low-rate
`llm-v1` schedule twice against the same engine, first straight through the
engine executor and then through a passthrough worker, and reports both runs'
TTFT and TPOT percentiles and the worker run minus the direct run:

```sh
.venv/bin/python -m bench.synthetic.overhead --workload /tmp/llm-rate0.5.json \
  --output /tmp/overhead.json --engine-url http://127.0.0.1:8000 --latency-model latency.json
```

The latency model comes from `calibrate.py`. It sends the same requests,
spread over one window's prompt and output range, at each concurrency in
`--levels`, fits the model at each level, and picks as slots the highest level
whose p99 TPOT stays within `--tpot-slo-ms`:

```sh
.venv/bin/python -m bench.calibrate --trace data/BurstGPT_1.csv --output-dir /tmp/calibration \
  --engine-url http://127.0.0.1:8000 --seed 114 --levels 1 8 16 32 64 128
```

The token-budget policy needs a step model instead. `step_model.py` measures
it on an engine started with its default flags and writes the three
parameters, the fits, and the budget `tokens_per_step`. The engine for a
token-budget worker is then restarted with `--max-num-batched-tokens` set to
that budget, and `compare_policies.py` runs the `token-budget` configuration,
or `token-budget-calibrated` with calibration on, with `--step-model` and
`--tokens-per-step`. Both save the worker's prediction log next to the
workload:

```sh
.venv/bin/python -m bench.step_model --output /tmp/step_model.json \
  --engine-url http://127.0.0.1:8000
```

A fixed token budget per step is the idea of Sarathi-Serve (Agrawal et al.,
"Taming Throughput-Latency Tradeoff in LLM Inference with Sarathi-Serve",
OSDI 2024). [docs/design.md](docs/design.md) gives the policy's rule and its
limits.

For `llm-v1`, `compare_policies.py` also reads the engine's `/metrics`
before and after each run. It saves both snapshots next to the CSV and adds
`engine_*` columns: vLLM's own TTFT, inter-token, per-output-token and queue
time percentiles, its preemptions and admission rejections, and the most
requests it held waiting. `--save-request-timings` writes each request's
status, TTFT, TPOT, and prompt and output length for the named
configurations, with its `attempt_id` to join the prediction log.

## Simulate a run

`step_cost.py` measures engine steps directly on an engine started with its
default flags: while N requests with C-token prompts decode, it injects one
L-token prompt and reads that step's duration from the longer gap it causes
in every stream. It needs the engine's log for the KV cache size, and skips
grid points that would fill more than 80% of it. `fit_cost.py` fits the
engine cost model to the measured steps and reports every point's residual:

```sh
.venv/bin/python -m bench.step_cost --output /tmp/step_cost.json \
  --engine-url http://127.0.0.1:8000 --engine-log /tmp/vllm.log
.venv/bin/python -m bench.sim.fit_cost --step-cost /tmp/step_cost.json \
  --output /tmp/engine_cost.json
```

`bench.sim.replay` then replays a workload file against a simulated engine
with that cost, through a passthrough worker or, with `--step-model` and
`--tokens-per-step`, the token-budget worker (`--calibrate` for calibration).
It writes the same row and per-request timings as `compare_policies.py`:

```sh
.venv/bin/python -m bench.sim.replay --workload /tmp/llm-rate18-seed21.json \
  --engine-cost /tmp/engine_cost.json --max-num-batched-tokens 327 \
  --output /tmp/simulated.csv --request-timings /tmp/simulated-requests.csv
```

`docs/design.md` states the scheduling rules the simulation follows and what
it leaves out.

`bench.sim.routed` simulates a routed run: several such engines, each with a
token-budget worker, and in front of them the router's own `ReplicaView` and
strategy code, polled every `--poll-interval-ms` of simulated time. It writes
the report and per-request CSV that `bench.multi.replay` writes:

```sh
.venv/bin/python -m bench.sim.routed --workload /tmp/llm-rate114-seed21.json \
  --engine-cost /tmp/engine_cost.json --max-num-batched-tokens 327 \
  --replicas 4 --strategy predicted_wait --accounting seq --poll-interval-ms 50 \
  --step-model /tmp/step_model.json --tokens-per-step 327 --calibrate \
  --output /tmp/simulated-routed.json --request-timings /tmp/simulated-routed.csv
```

Nothing takes time between the simulated router and workers, so `time` and
`seq` accounting give identical runs there; see `docs/design.md`.

## Route across replicas

`bench.multi.replay` replays an llm-v1 workload across several running
workers. At each arrival it asks the router for a replica and sends the
request straight to that worker:

```sh
.venv/bin/python -m bench.multi.replay --workload /tmp/llm-rate18-seed21.json \
  --replica worker-1=127.0.0.1:50051 --replica worker-2=127.0.0.1:50052 \
  --strategy least_pending --accounting seq --poll-interval-ms 100 \
  --output /tmp/routed.json --request-timings /tmp/routed-requests.csv
```

`--strategy` is `round_robin`, `p2c`, `least_pending` or `predicted_wait`
(which also takes `--step-model` and `--tokens-per-step`), and `--accounting`
is `none`, `time` or `seq`. The report has the single-worker summary plus
each replica's request count and SLO goodput, the imbalance of accepted
prompt tokens across replicas (largest over mean), the p50 and p99 send
lateness and the router's decision time. The per-request CSV adds the
`replica` and `send_lateness_ms` columns. `docs/design.md` explains the
accounting rules.

## Status

Each round's directory under `bench/results/` has its own README with the
criteria written before the runs, the verdicts and what is not explained.

| round | what was measured | result |
|---|---|---|
| [1](bench/results/2026-11-30-rtx4090/) | calibration, the worker's overhead, and sixteen admission configurations on three trace segments, one RTX 4090 | up to 0.8C every configuration is the same; above 1.0C most misses on two segments are TPOT misses, which a first-token deadline does not act on |
| [2](bench/results/2026-12-01-rtx4090-round2/) | the engine step model, a per-step token budget B* derived from it, and the token-budget policy, with predictions written before the runs | with B* no success went over the TPOT SLO on those two segments at 1.2C, and the best B* configuration reached 2.0 to 4.5 times the default engine; three of four criteria passed |
| [3](bench/results/2026-12-01-rtx4090-round3/) | token-budget admission with online calibration, a capacity sweep from 0.6C to 1.5C | 1.6 to 3.5 times the default engine's SLO goodput at 1.5C, most of it from the per-step budget |
| [4](bench/results/2026-12-14-rtx4090-round4/) | engine steps measured directly, a five-parameter cost model, the simulator checked against same-machine runs | three of four criteria failed; the simulator is within 3.2% only for B* with admission |
| [5](bench/results/2026-12-15-4xrtx4090-round5/) | four replicas behind the router: four strategies, stale load views, three accounting modes; 600 s trace segments | R1 to R4 pass, R5 (simulator) fails; the segments were shorter than the brief's 2400 s |
| [5b](bench/results/2026-12-15-4xrtx4090-round5b/) | round 5 again with 2400 s segments | R1 to R4 pass, R5 fails (mean error 3.4%, two runs off by about 15%) |

## License

Apache License 2.0. See [LICENSE](LICENSE).
