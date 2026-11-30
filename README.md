# inference-worker

A model-serving worker that makes its admission decisions explicit and its load
observable. The name is a working title.

A worker is one process that owns one model executor. It decides whether to
accept each request, keeps accepted requests in a bounded queue, runs them, and
reports its load to callers. This repository contains the worker, its gRPC
interface, and an open-loop replay client for measuring it.

## What the worker does

- **Bounded admission.** One execution slot and a FIFO waiting queue of
  configurable size `Q`. When the slot is busy and the queue is full, a new
  request is rejected with `OVERLOADED` instead of waiting without limit.
- **Deadlines.** Every request carries a remaining time budget. A request whose
  deadline passes before it starts is never executed.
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
  request is admitted, and can poll a snapshot with `state_seq`, queue length,
  queued work, and remaining running work. Because both numbers come from the
  same counter, a caller can tell whether a snapshot already includes one of
  its own admissions (`admission_seq <= state_seq`) and avoid counting that
  request twice when it estimates the worker's load.

The executor is a callable `execute(attempt) -> bytes`. The one included here is
synthetic: it sleeps for the duration named in the request and echoes the
payload. It exists so that admission, queueing, and timing behavior can be
tested deterministically without a model.

## Layout

| Path | Contents |
| --- | --- |
| `src/worker/state.py` | Admission, queue, slot, cancellation, retention, and snapshots. Standard library only. |
| `src/worker/executor.py` | Execution loop and the synthetic executor. |
| `src/worker/server.py` | gRPC adapter: input validation, deadlines, streaming of admission and outcome. |
| `src/worker/client.py` | Sends one request and prints the events and a snapshot. |
| `proto/worker.proto` | The `WorkerService` interface. |
| `bench/synthetic/workload.py` | Generates a repeatable arrival schedule from a seed. |
| `bench/synthetic/replay.py` | Replays a schedule against one worker and records per-request results and periodic snapshots. |
| `tests/worker/`, `tests/bench/` | Unit tests and tests over real localhost gRPC connections. |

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
Server options: `--queue-capacity` (default 4), `--record-capacity` (default
1024), `--retention-seconds` (default 60).

The request payload is UTF-8 JSON such as `{"work_ns":10000000,"text":"hello"}`.
`work_ns` is an integer from 0 to 5,000,000,000 and `text` is optional. Payloads
are limited to 64 KiB, IDs to 128 characters, and time budgets to 60 seconds.

## Test

```sh
.venv/bin/python -m unittest discover -s tests/worker -v
.venv/bin/python -m unittest discover -s tests/bench -v
```

`test_state.py` and `test_retention.py` exercise the state machine directly.
`test_server.py` and `test_replay.py` start real gRPC servers on localhost.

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

## Status

The worker currently runs the synthetic executor with one execution slot. Not
yet implemented: a real model executor, more than one concurrent execution, and
admission policies other than bounded FIFO.
