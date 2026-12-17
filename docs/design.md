# Worker design

This note describes how `src/worker/state.py` and `src/worker/policy.py`
track one attempt from admission to its end. Every operation below runs under
the single state lock.

## Lifecycle of a record

`WorkerState` keeps one record per admitted attempt ID.

```
                 ┌──────────► reserved ──start()──► started ──finish()──► finished
admit_with_status│               ▲ │
   (accepted)    │   slot freed  │ │ cancel(), or expired at start()
                 └─► queued ─────┘ └───────────────────────────────────► cancelled
                       │
                       └── cancel() ───────────────────────────────────► cancelled
```

| Transition | Triggered by |
| --- | --- |
| accepted → reserved | `admit_with_status`, when a slot is free. |
| accepted → queued | `admit_with_status`, when every slot is held and the policy accepts. |
| queued → reserved | `_release_slot`, inside `finish()`, `cancel()`, or the expiry path of `start()`. The policy's `next_index` picks the record. |
| reserved → started | `start()`, called by an executor thread. It takes the earliest reserved record. |
| started → finished | `finish()`, called by the executor thread when the computation returns or raises. |
| reserved or queued → cancelled | `cancel()`, called by the gRPC handler when the RPC ends or its deadline passes. |
| reserved → cancelled | `start()`, when the record's deadline has passed or its RPC has ended. |

A started record cannot be cancelled. `cancel()` returns `False` and wakes the
RPC handler, but the slot stays held until `finish()`. A finished or cancelled
record is terminal: it leaves the slots and the queue and is kept until
`expires_ns`, the later of the retention interval and its own deadline, so a
duplicate request can still read its receipt and outcome.

## Deadlines and the llm-v1 artifact

An attempt's deadline is when its first output is due. It is the request's
`remaining_budget_ns` from arrival, cut short by the RPC's own timeout. The
first output of a `synthetic-v1` attempt is its result and that of an
`llm-v1` attempt is its first token. The RPC's own timeout bounds the whole
call.

- A `synthetic-v1` attempt's only output is its result, so the RPC handler
  waits for the outcome until the deadline and answers `DEADLINE_EXCEEDED`
  after it.
- An `llm-v1` attempt streams tokens from an engine, and its deadline is the
  first-token deadline. The engine executor reads the attempt's
  `ExecutionLimits` (deadline and cancel event) from `execution_limits()` and
  closes the engine connection if no token has arrived by the deadline or
  once the RPC ends. After the first token only the RPC's own timeout bounds
  the attempt, so the handler waits for the outcome until that timeout.
  When the first token arrives, the executor calls the limits'
  `first_output`, and the state records the time on the record under the
  lock. From then on the record counts as decoding in the load that
  admission gives the policy. If the policy predicted the first output, it
  is told the actual wait (see "Calibration" below).

In both cases a record whose deadline passes before `start()` is cancelled
without running, and a stopped engine stream ends as a failed outcome, which
frees the slot through `finish()`.

An `llm-v1` payload is `{"prompt_tokens": int, "output_tokens": int}`. The
worker turns it into two estimates with a `LatencyModel`: the time to the first
token, `a * prompt_tokens + b`, and the time the attempt holds its slot, which
adds `c * (output_tokens - 1)`. With `assumed_output_tokens` set, the slot
estimate uses that fixed length instead of the request's.

## Invariants

- At most `slots` records hold a slot. The slot list keeps them in
  reservation order, so the first one without `started_ns` is the earliest
  reserved.
- A record is queued only while every slot is held. Whenever a slot is freed
  and the queue is not empty, `_release_slot` moves a queued record into it
  before the lock is released, so a later admission never sees a free slot
  with records still waiting.
- Every active record is in exactly one of the slots or the queue. Terminal
  records are in neither and have `expires_ns` set. Active records are never
  evicted.
- At most `slots + policy.queue_capacity` records are active, because every
  policy rejects once `queue_capacity` records wait.
- The record table holds at most `record_capacity` entries, active and
  retained together.

## Sequence numbers

One counter, `state_seq`, is advanced under the lock by each of these and by
nothing else:

- an accepted admission (its value becomes the receipt's `admission_seq`);
- `start()` claiming a record, or cancelling an expired reserved record;
- `finish()` recording an outcome (its value is the outcome's `state_seq`);
- `cancel()` removing a record that had not started;
- every `snapshot()`, even when the load is unchanged.

Rejections and duplicate admissions do not advance it, and neither does
recording a first output: no receipt or outcome refers to a first output, and
the next snapshot, read under the same lock, sees it anyway. A snapshot with
`state_seq = s` therefore already reflects every admission with
`admission_seq <= s`. A snapshot reports `running_count`, the number of held
slots, and `remaining_running_work_ns`, the sum over held slots of the
estimated work left: the full estimate for a reserved record, and the estimate
minus elapsed time, floored at zero, for a started one. It also reports the
two loads the token-budget policy decides from, `pending_prompt_tokens` and
`decoding_count` (the same values admission would put in `Load`), and
`wait_correction`, that policy's current correction factor (1 for every other
policy). All of them are read under the lock that assigns the snapshot's
`state_seq`. Because first outputs take no sequence number, two snapshots can
differ in `pending_prompt_tokens` and `decoding_count` with nothing else
between them.

## Policies

A policy is asked two questions under the lock: `decide(load, candidate)`
returns a `Decision`, whose `rejection` is a rejection reason or `None` to
accept, and `next_index(queued)` returns which queued record takes a freed
slot. It only computes. The policy check sits where the original capacity
check was, after the session, duplicate, closed, expired-deadline, and work
checks, and before the record table check.

A policy may predict when the candidate's first output comes. It then
returns a `Prediction` in the decision, the predicted wait from admission
and the correction it applied, and implements `record_wait()`. The state
keeps the prediction and the admission time on the accepted record and
reports the record's actual wait back through `record_wait()`, under the
lock, in two cases: when its first output arrives, with the time since
admission; and when it ends without one after its deadline has passed
(stopped by the engine executor, expired before `start()`, or cancelled),
with the time it had waited by then. A record that ends without a first
output before its deadline, for example because its RPC ended, is not
reported. Only `TokenBudgetDeadline` predicts.

Every policy also says whether it `needs_prompt_tokens`. When it does, the
RPC handler rejects a request whose artifact has no prompt length,
`synthetic-v1`, with `INVALID_INPUT`, the same path as a malformed payload,
so admission never sees it.

`load` holds the current time, the number of free slots, the remaining
estimated work of each held slot, and the queued records' estimated work and
deadlines in acceptance order. For `llm-v1` it also holds
`pending_prompt_tokens`, the prompt tokens of every active record without a
first output, queued or holding a slot, and `decoding_count`, the records
holding a slot that have their first output. `candidate` is the new attempt's
estimate, deadline and prompt length.

Every policy has a `queue_capacity` and starts with the same check: if every
slot is held and `queue_capacity` records wait, reject with `OVERLOADED`.

**Execute stream limit.** Each admitted attempt keeps its Execute stream open
until it ends, and `WorkerService` refuses streams beyond a fixed limit with
`RESOURCE_EXHAUSTED`. `WorkerServer` sets that limit to
`slots + policy.queue_capacity + SPARE_EXECUTE_STREAMS`, from the policy it
runs rather than a separate setting. The policy therefore always rejects
before the streams run out. The 64 spare streams leave room for duplicates
and rejections: BurstGPT timestamps have one-second resolution, so a scaled
trace delivers many requests at the same instant, and each one needs a stream
to be told `OVERLOADED`. With no policy given, `WorkerServer` builds
`BoundedFifo(queue_capacity)`, exactly as `WorkerState` does.

**BoundedFifo(queue_capacity)**, the default. Only the common check. Freed
slots go to the oldest queued record.

**WorkCapFifo(queue_capacity, max_queued_work_ns)**. After the common check,
reject with `OVERLOADED` when every slot is held and the queued estimated work
plus the candidate's exceeds `max_queued_work_ns`. Freed slots go to the
oldest queued record.

**DeadlineAware(queue_capacity)**. After the common check, plan from the
arrival time `t`:

1. Each slot becomes free at `t` if empty, at `t` plus the full estimate if
   reserved, and at `t` plus the remaining estimate if started.
2. Sort the queued records and the candidate by deadline, earliest first.
   Equal deadlines keep acceptance order, with the candidate last. A record
   without a deadline sorts after all others.
3. Give each record in turn to the slot that becomes free first. It starts
   at that slot's free time, produces its first output after its estimated
   time to the first token, and holds the slot until its estimated work ends,
   which becomes the slot's new free time.

Accept only if every planned record with a deadline produces its first output
no later than it; otherwise reject with `DEADLINE_INFEASIBLE`. A synthetic
record has no separate first-token estimate, so its first output is its end
and the rule is the original one: it must end by its deadline. Freed slots go to the queued
record with the earliest deadline, ties to the oldest, which is the order
the plan assumed. `DEADLINE_INFEASIBLE` is a prediction from estimates;
`DEADLINE_EXHAUSTED` means the deadline had already passed when the request
arrived.

**TokenBudgetDeadline(queue_capacity, step_model, tokens_per_step)**, for
`llm-v1` only. It models the engine rather than the worker's slots, so it is
meant for a worker whose slots match the engine's `--max-num-seqs` and an
engine started with `--max-num-batched-tokens tokens_per_step`. After the
common check:

1. `prefill_room = tokens_per_step - decoding_count`, the budget each engine
   step has left for prompts after one decode token per decoding record. If
   it is not positive, reject with `DEADLINE_INFEASIBLE`.
2. The candidate's first token comes after
   `steps = ceil((pending_prompt_tokens + candidate prompt) / prefill_room)`
   steps, each lasting `step_model.step_ns(decoding_count, prefill_room)`.
3. The predicted wait is `steps * step`. Reject with `DEADLINE_INFEASIBLE`
   if the candidate has a deadline and `now + correction * predicted wait`
   is after it. The correction is 1 unless calibration is on.

Freed slots go to the oldest queued record: the engine prefills in arrival
order, and the worker's queue is used only once every slot is held.

**Calibration.** The step model is measured with short prompts and does
not see context length, so its predicted waits are off by an amount that
stays steady within a workload and differs between workloads. With
`calibrate` set, `TokenBudgetDeadline` corrects them from what it observes.
Each wait the state reports (see above) is a sample, the ratio of actual to
predicted wait, if the record had a deadline and its predicted wait was at
least half its budget, the deadline minus its admission time; a shorter
prediction is dominated by fixed overhead. The policy keeps the latest 64
samples. The correction is `max(1, nearest-rank 90th percentile of the
samples)`, and 1 while there are fewer than 16. The four numbers are named
constants in `policy.py`. Without `calibrate` the correction is always 1,
which is the uncalibrated policy.

**Prediction log.** Given a file, `WorkerServer` writes one CSV row per
accepted record that the policy made a prediction for, once the record
ends: `attempt_id`, the uncorrected `predicted_wait_ns`, the `correction`
applied at admission, `actual_wait_ns` (empty without a first output),
`budget_ns` (empty without a deadline), and `ending` (`completed`, `failed`,
`expired`, or `cancelled`). The state only queues a row while it holds its
lock; a thread of the log's own writes it to the file.

**The step model.** `StepModel` says how long one engine step takes:
`step_base_ns + ns_per_decoding_sequence * decoding records +
ns_per_prefill_token * prompt tokens`. `bench/step_model.py` fits it on an
engine started with default flags: the decode terms from the TPOT of N
requests decoding together, the prefill term from the slope of a lone
request's TTFT against its prompt length. It also derives the budget
`tokens_per_step = floor((0.9 * TPOT SLO - step_base_ns) / max(per-token
costs))`, the most tokens a step can hold and still finish within 90% of the
TPOT SLO. The idea of a fixed token budget per step, sized so that a step
never stalls the decoding requests, comes from Sarathi-Serve (Agrawal et al.,
"Taming Throughput-Latency Tradeoff in LLM Inference with Sarathi-Serve",
OSDI 2024).

**Known limits of the token-budget policy.**

- The budget is static. The engine's `--max-num-batched-tokens` is fixed when
  it starts, so the budget cannot shrink when many requests decode or grow
  when few do. Adjusting it with the load would mean changing the engine.
- The prediction assumes the engine prefills prompts in arrival order and
  fills every step's budget. `pending_prompt_tokens` counts a prompt in full
  until its first token, even when part of it is already prefilled, so the
  prediction errs late and the policy errs towards rejecting.
- The decoding count is taken at admission. Records that finish or start
  decoding while the candidate waits change the real step time.
- Calibration can only raise predicted waits, never lower them below the
  model's. Once the correction exceeds 2, every accepted record's predicted
  wait is under half its budget, so no new record is a sample and the
  correction stays where it is until the policy is restarted, even if the
  load changes.

## Simulating the engine

`bench/sim/` replays a workload against a model of the engine instead of a
GPU, to predict a run's goodput and TPOT before measuring it. It is a bench
tool; the worker does not use it.

**Engine cost.** `EngineCost` gives one step's duration as
`base + a * n + a2 * n**2 + b * prefill_tokens + c * context_tokens`, where n
is the number of decoding requests and `context_tokens` the sum, over them,
of prompt length plus tokens generated so far. Unlike `StepModel`, whose
decode and prefill terms come from two separate measurements, it is fitted
(`bench/sim/fit_cost.py`, ordinary least squares) to steps that decode and
prefill together, measured by `bench/step_cost.py`: while N requests decode,
a request with an L-token prompt is injected, its prompt is prefilled in one
step, and every decoding stream sees one longer gap between tokens, the
duration of that step. This needs the engine to send one token per streamed
chunk, which the script checks first.

**Scheduling.** `EngineSim` runs one step at a time in integer nanoseconds:
decoding requests take one token each from `max_num_batched_tokens`, the rest
goes to prefilling requests in arrival order, possibly to part of a prompt,
with at most `max_num_seqs` requests in a step. A request submitted during a
step joins the next one. A request without its first token by its deadline is
given up and its prefill is not returned, as the worker closes the connection
at the deadline. With `max_num_queued_tokens`, a request is refused (HTTP 503)
when the requests still in prefill hold at least that many prompt tokens;
vLLM 0.34.0 counts each such request's whole prompt, however much of it is
done, and does not add the new request's own length. KV cache capacity and
preemption are not modelled. The module docstring lists the rules in full.

**Replay.** `bench/sim/replay.py` puts a passthrough worker or a token-budget
worker in front of the engine. The token-budget worker calls the real
`TokenBudgetDeadline` with `Load` and `RecordEstimate` built as `WorkerState`
builds them, and reports actual waits to it the same way, so calibration runs
too. The worker predicts with `step_model.json` and the engine runs on
`engine_cost.json`, kept apart as in a real run. Its rows and per-request
timings have the columns of `compare_policies.py`, without the engine
histograms, so the result analyses read simulated and measured runs alike.

**Several replicas.** `bench/sim/routed.py` runs several engine and
token-budget worker pairs, each exactly as the single replay runs one, behind
a simulated router. The router is the real code: a `ReplicaView` per replica
under one accounting rule, and the `ReplicaPicker` the `Router` decides with
(see "Routing across replicas"). What the `Router`'s polling thread and the
replay client do is replaced by events in simulated time: at time 0 and every
poll interval every worker answers a snapshot of its state at that instant,
which goes to its view as if polled at that instant; each arrival is picked,
put on account and admitted or rejected at once, and its receipt or rejection
reaches the view at once; a request's end reaches the view at once. At equal
times polls run first, then arrivals, then steps. With one replica, requests
get exactly the single replay's results.

The simulation leaves out every delay between router and workers: network,
decision time, polling time, receipts arriving after a poll. Under those
conditions `time` and `seq` drop each send at the same snapshot and give
identical runs, so the simulation cannot tell them apart; the measured
difference between them comes entirely from what it leaves out. As in the
single replay, a step's results take effect when the step starts, so a
snapshot taken during a step already shows the step's first tokens and
finished requests, up to one step early.

## Routing across replicas

`src/router/router.py` puts one `Router` in front of several workers. It is
used in-process by `bench/multi/replay.py`; nothing in the worker depends on
it.

**It decides and does not forward.** A client calls `choose()` for a
replica, then calls that worker's `Execute` itself. A forwarding router would
sit on every token of every stream, adding a hop and a copy to each token's
latency and making TPOT depend on the router's own scheduling; it would also
have to relay cancellation and deadlines. A decision only needs the
replicas' load, which the router reads by polling, so routing stays off the
token path and its cost is the decision itself, which the router times
(`decision_ns`). The client reports back what the worker answered:
`record_receipt()` with the `admission_seq` when the receipt arrives, and
`record_result()` once the request was rejected or has ended. The router does
not reject or retry; a request the chosen worker rejects is rejected.

**Views.** For each replica the router keeps a `ReplicaView`: the latest
snapshot and, on account, the sends the snapshot may not include yet
(`AccountedSend`: request ID, prompt tokens, the time `choose()` picked the
replica, and the receipt's `admission_seq`, empty until the receipt
arrives). The view's `pending_prompt_tokens` is the snapshot's plus the
prompt tokens of every send on account; its `decoding_count` is the
snapshot's. One polling thread waits `poll_interval`, calls `GetWorkerState`
on every replica in turn, gives each snapshot to its view, and repeats.
`start()` takes one snapshot of each replica first, so no view is ever empty,
except under `local_count`, which never polls (see below). The router times
every `GetWorkerState` call (`poll_ns`).
A poll that runs past its 1 s deadline is dropped and counted for that
replica (`poll_timeouts`, reported by the multi-replica replay), and the
view keeps its last snapshot: a busy worker answered one poll in 1.27 s in
round 5b, and that should not end the run. Any other poll error stops
polling and `stop()` raises it.
Every view is read and changed under one lock, and `choose()` decides and
puts the send on account under it, so two decisions never miss each other's
send.

**Strategies.** `ReplicaPicker` holds the strategies, separate from polling
so the simulator can pick with the same code. `round_robin` takes replicas
in turn. `p2c` draws two
distinct replicas and takes the one with fewer pending prompt tokens.
`least_pending` takes the fewest pending prompt tokens, ties broken at
random. `predicted_wait` computes, for each replica, the same
`predicted_wait_ns()` the token-budget policy admits with, from the step
model, `tokens_per_step`, the view's two loads and the request's prompt,
multiplies it by the snapshot's `wait_correction`, and takes the smallest,
ties broken at random. A replica with no prefill room predicts an infinite
wait. `local_count` takes the replica with the fewest of the router's own
requests in flight, ties broken at random. A request is in flight from
`choose()` until its result is known, rejected or ended, whatever the
accounting rule. `local_count` reads no snapshot, so with it the router
never polls and the accounting rule and poll interval do not matter. It
cannot see load that reaches a replica without passing through the router,
except through its own requests on that replica taking longer to end.

**Accounting.** The three rules differ only in which sends a new snapshot
takes off the account. Under `time` and `seq`, a send also leaves the account
as soon as its result is known, rejected or ended.

- `none` keeps no account. The view is the snapshot, so between polls every
  decision sees the same load, and `least_pending` or `predicted_wait` send
  every request of that interval to the replica that looked lightest when it
  was polled. The longer the interval, the larger these herds.
- `time` drops every send made before the snapshot's `GetWorkerState`
  request was sent, on the assumption that a send made earlier has reached
  the worker before the poll did. It errs in both directions. A send made
  just before the poll can reach the worker after it, because the request
  and the poll travel on different connections or because the client sends a
  moment after `choose()` returns. The snapshot then lacks it and the account
  no longer has it, so the replica looks lighter than it is until the next
  poll. And a send the worker already counted stays on account while it is
  newer than the poll, so it is counted twice until the next snapshot drops
  it.
- `seq` drops a send once the snapshot's `state_seq` is at least its
  `admission_seq`. The worker assigns both from one counter under one lock
  (see "Sequence numbers"), so a snapshot with `state_seq >= admission_seq`
  includes that admission, whatever order the messages arrived in. It never
  drops a send too early. It keeps one too long when the receipt arrives
  after the snapshot that covers it: the send has no `admission_seq` yet when
  that snapshot arrives, so it stays, and is counted both in the snapshot and
  on account until the next snapshot after the receipt. With a short
  interval this is rare; with a long one it adds at most one interval of
  double counting for each request whose receipt was slower than a poll.

Both `time` and `seq` add a send's whole prompt while it is on account, even
once the worker has produced its first token and counts it as decoding
instead; the worker's own `pending_prompt_tokens` counts a prompt in full
until its first token, so the error is in the same direction as the
snapshot's. Sequence numbers belong to one `worker_session`; a restarted
worker starts them again, which this bench does not do.
