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

Rejections and duplicate admissions do not advance it. A snapshot with
`state_seq = s` therefore already reflects every admission with
`admission_seq <= s`. A snapshot reports `running_count`, the number of held
slots, and `remaining_running_work_ns`, the sum over held slots of the
estimated work left: the full estimate for a reserved record, and the estimate
minus elapsed time, floored at zero, for a started one.

## Policies

A policy is asked two questions under the lock: `rejection(load, candidate)`
returns a rejection reason or `None`, and `next_index(queued)` returns which
queued record takes a freed slot. It only computes. The policy check sits
where the original capacity check was, after the session, duplicate, closed,
expired-deadline, and work checks, and before the record table check.

`load` holds the current time, the number of free slots, the remaining
estimated work of each held slot, and the queued records' estimated work and
deadlines in acceptance order. `candidate` is the new attempt's estimate and
deadline.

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
