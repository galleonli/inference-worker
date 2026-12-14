"""Admission and snapshots for a worker with a fixed number of execution slots."""

from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from functools import partial
from threading import Condition, Event, Lock
from time import monotonic_ns

from .policy import BoundedFifo, Load, Policy, Prediction, RecordEstimate, TokenBudgetDeadline
from .prediction_log import PredictionLog, PredictionRow


@dataclass(frozen=True)
class Attempt:
    """Input and estimated cost for one execution attempt."""
    request_id: str
    attempt_id: str
    gateway_session: str
    artifact_id: str
    payload: bytes
    estimated_work_ns: int
    # Estimated time from start to the first output. None means the output
    # appears only when execution ends, so it equals estimated_work_ns.
    estimated_first_token_ns: int | None = None
    # Prompt length of an llm-v1 attempt. None for artifacts without a prompt.
    prompt_tokens: int | None = None


@dataclass(frozen=True)
class ExecutionLimits:
    """When a started attempt should stop early: at its deadline, or once cancel_event is set.

    An executor that streams calls first_output once, when the attempt
    produces its first output, so the state can tell the attempt from those
    still waiting for theirs.
    """
    deadline_ns: int | None
    cancel_event: Event | None
    first_output: Callable[[], None] | None = None


@dataclass(frozen=True)
class Receipt:
    """Admission record returned for both new and duplicate requests."""
    worker_id: str
    worker_session: int
    attempt_id: str
    admission_seq: int
    estimated_work_ns: int


@dataclass(frozen=True)
class Snapshot:
    """Worker load at a single state sequence."""
    worker_id: str
    worker_session: int
    state_seq: int
    running_count: int
    queued_count: int
    queued_work_ns: int
    remaining_running_work_ns: int
    # The prompt tokens and decoding records that admission would give the
    # policy as Load.pending_prompt_tokens and Load.decoding_count.
    pending_prompt_tokens: int
    decoding_count: int
    # TokenBudgetDeadline.correction(), and 1 for every other policy.
    wait_correction: float


@dataclass(frozen=True)
class ExecutionOutcome:
    attempt_id: str
    state_seq: int
    output: bytes | None
    error: str | None
    execution_duration_ns: int


@dataclass(frozen=True)
class AdmissionResult:
    receipt: Receipt
    duplicate: bool
    outcome: ExecutionOutcome | None = None


# eq=False: slot and queue lookups must match this record object, not equal fields.
@dataclass(eq=False)
class _Record:
    attempt: Attempt
    receipt: Receipt
    admitted_ns: int
    # The policy's prediction of the first output, if it makes one.
    prediction: Prediction | None = None
    started_ns: int | None = None
    first_output_ns: int | None = None
    outcome: ExecutionOutcome | None = None
    cancelled: bool = False
    deadline_ns: int | None = None
    cancel_event: Event | None = None
    expires_ns: int | None = None
    response_ready: Event = field(default_factory=Event)


def _estimate(attempt: Attempt, deadline_ns: int | None) -> RecordEstimate:
    return RecordEstimate(
        attempt.estimated_work_ns, deadline_ns, attempt.estimated_first_token_ns,
        attempt.prompt_tokens,
    )


def _budget_ns(record: _Record) -> int | None:
    # The time the record was given from admission to its deadline.
    if record.deadline_ns is None:
        return None
    return record.deadline_ns - record.admitted_ns


def _remaining_work_ns(record: _Record, now_ns: int) -> int:
    # A reserved record has its full estimate left. A started one can reach
    # zero while it still runs, because the estimate may be too short.
    work = record.attempt.estimated_work_ns
    if record.started_ns is None:
        return work
    return max(0, work - (now_ns - record.started_ns))


class AdmissionRejected(Exception):
    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason


class WorkerClosed(RuntimeError):
    pass


class WorkerState:
    """A fixed number of execution slots with a waiting queue bounded by a policy.

    Inputs are validated by the caller. Admission reserves a free slot or
    queues the record; start() claims the earliest reserved record for
    execution. Terminal records remain for the configured retention.

    The policy decides which attempts are accepted and which queued record
    takes a freed slot. queue_capacity only builds the default policy,
    BoundedFifo(queue_capacity), which is the original rule. A given policy
    carries its own queue_capacity. When the policy predicts an accepted
    record's first output, the state reports the record's actual wait back to
    it and, if prediction_log is given, logs the record once it ends.

    Invariants, all under the lock:
    - At most `slots` records hold a slot, kept in reservation order. A slot
      record is reserved until start() sets started_ns, then started.
    - A record waits in the queue only while every slot is held, so a freed
      slot is always refilled from the queue before admission can see it.
    - Every active record is in exactly one of the slots or the queue.
      Terminal records are in neither and have expires_ns set.
    - Every policy rejects once the queue holds its queue_capacity records,
      so at most slots + queue_capacity records are active.
    """

    def __init__(
        self, worker_id: str, worker_session: int, queue_capacity: int,
        *, slots: int = 1, policy: Policy | None = None,
        record_capacity: int = 1024, retention_ns: int = 60_000_000_000,
        prediction_log: PredictionLog | None = None,
    ):
        if queue_capacity < 0:
            raise ValueError("queue_capacity must be nonnegative")
        if record_capacity < 1:
            raise ValueError("record_capacity must be positive")
        if retention_ns <= 0:
            raise ValueError("retention_ns must be positive")
        self._worker_id = worker_id
        self._worker_session = worker_session
        self._policy = policy if policy is not None else BoundedFifo(queue_capacity)
        self._record_capacity = record_capacity
        self._retention_ns = retention_ns
        self._prediction_log = prediction_log
        self._state_seq = 0
        self._slot_count = slots
        self._slots: list[_Record] = []
        self._queue: deque[_Record] = deque()
        self._attempts: dict[str, _Record] = {}
        self._lock = Lock()
        self._ready = Condition(self._lock)
        self._closed = False

    def close(self) -> None:
        """Stop accepting new tasks and wake waiting threads."""
        with self._ready:
            self._closed = True
            self._ready.notify_all()

    def admit(self, attempt: Attempt, expected_worker_session: int) -> Receipt:
        """Reserve capacity or return the existing receipt for a duplicate."""
        return self.admit_with_status(attempt, expected_worker_session).receipt

    def admit_with_status(
        self, attempt: Attempt, expected_worker_session: int, *,
        deadline_ns: int | None = None, cancel_event: Event | None = None,
    ) -> AdmissionResult:
        """Return the receipt and duplicate status from the same admission check."""
        with self._lock:
            if expected_worker_session != self._worker_session:
                raise AdmissionRejected("SESSION_MISMATCH")

            now_ns = monotonic_ns()
            self._prune(now_ns)
            previous = self._attempts.get(attempt.attempt_id)
            if previous is not None:
                if attempt != previous.attempt:
                    raise AdmissionRejected("ATTEMPT_ID_CONFLICT")
                return AdmissionResult(previous.receipt, True, previous.outcome)

            if self._closed:
                raise WorkerClosed("worker is closed")
            if (
                (deadline_ns is not None and now_ns >= deadline_ns)
                or (cancel_event is not None and cancel_event.is_set())
            ):
                raise AdmissionRejected("DEADLINE_EXHAUSTED")
            if attempt.estimated_work_ns < 0:
                raise ValueError("estimated_work_ns must be nonnegative")
            load = Load(
                now_ns=now_ns,
                free_slot_count=self._slot_count - len(self._slots),
                slot_remaining_work_ns=[
                    _remaining_work_ns(record, now_ns) for record in self._slots
                ],
                queued=self._queued_estimates(),
                pending_prompt_tokens=self._pending_prompt_tokens(),
                decoding_count=self._decoding_count(),
            )
            decision = self._policy.decide(load, _estimate(attempt, deadline_ns))
            if decision.rejection is not None:
                raise AdmissionRejected(decision.rejection)
            if len(self._attempts) >= self._record_capacity:
                raise AdmissionRejected("METADATA_CAPACITY")
            self._state_seq += 1
            receipt = Receipt(
                worker_id=self._worker_id,
                worker_session=self._worker_session,
                attempt_id=attempt.attempt_id,
                admission_seq=self._state_seq,
                estimated_work_ns=attempt.estimated_work_ns,
            )
            record = _Record(
                attempt, receipt, now_ns, decision.prediction,
                deadline_ns=deadline_ns, cancel_event=cancel_event,
            )
            if len(self._slots) < self._slot_count:
                self._slots.append(record)
            else:
                self._queue.append(record)
            self._attempts[attempt.attempt_id] = record
            self._ready.notify()
            return AdmissionResult(receipt, False)

    def start(self, block: bool = False) -> Attempt | None:
        """Claim the earliest reserved task once. Caller executes it outside the lock.

        Returns None when nothing is reserved and block is False, or when the
        state is closed and no queued record is left to reach a slot.
        """
        with self._lock:
            while True:
                reserved = [record for record in self._slots if record.started_ns is None]
                if reserved:
                    record = reserved[0]
                    now_ns = monotonic_ns()
                    if (
                        (record.deadline_ns is not None and now_ns >= record.deadline_ns)
                        or (record.cancel_event is not None and record.cancel_event.is_set())
                    ):
                        record.cancelled = True
                        self._retain(record, now_ns)
                        self._record_ended(record, now_ns, "expired")
                        record.response_ready.set()
                        self._state_seq += 1
                        self._release_slot(record)
                        continue
                    record.started_ns = now_ns
                    self._state_seq += 1
                    return record.attempt
                # Nothing is reserved, so only a queued record could still be
                # claimed, once a started one finishes and frees its slot.
                if self._closed and not self._queue:
                    return None
                if not block:
                    return None
                self._ready.wait()

    def finish(
        self, attempt_id: str, *, output: bytes | None = None,
        error: str | None = None,
    ) -> ExecutionOutcome:
        """Record actual completion and reserve the slot for the next queued task."""
        if (output is None) == (error is None):
            raise ValueError("provide either output or error")
        with self._lock:
            record = self._attempts[attempt_id]
            if record.outcome is not None:
                if (output, error) != (record.outcome.output, record.outcome.error):
                    raise ValueError("conflicting completion")
                return record.outcome
            if record not in self._slots or record.started_ns is None:
                raise ValueError("attempt is not running")
            now_ns = monotonic_ns()
            self._state_seq += 1
            record.outcome = ExecutionOutcome(
                attempt_id=attempt_id,
                state_seq=self._state_seq,
                output=output,
                error=error,
                execution_duration_ns=now_ns - record.started_ns,
            )
            self._retain(record, now_ns)
            self._record_ended(record, now_ns, "completed" if error is None else "failed")
            self._release_slot(record)
            record.response_ready.set()
            self._ready.notify()
            return record.outcome

    def cancel(self, attempt_id: str, *, admission_seq: int | None = None) -> bool:
        """Return True if execution was prevented; late RPC cleanup is harmless."""
        with self._lock:
            record = self._attempts.get(attempt_id)
            if record is None or (
                admission_seq is not None and record.receipt.admission_seq != admission_seq
            ):
                return False
            # Wake the RPC handler even if computation must keep running.
            record.response_ready.set()
            if record.cancelled:
                return True
            if record.started_ns is not None:
                return False
            if record in self._slots:
                self._release_slot(record)
            else:
                self._queue.remove(record)
            record.cancelled = True
            now_ns = monotonic_ns()
            self._retain(record, now_ns)
            self._record_ended(record, now_ns, "cancelled")
            self._state_seq += 1
            self._ready.notify()
            return True

    def execution_limits(self, attempt_id: str) -> ExecutionLimits:
        """Return the deadline and cancel event an admitted attempt was given.

        The limits' first_output records the attempt's first output in this state.
        """
        with self._lock:
            record = self._attempts[attempt_id]
            return ExecutionLimits(
                record.deadline_ns, record.cancel_event,
                partial(self.record_first_output, attempt_id),
            )

    def record_first_output(self, attempt_id: str) -> None:
        """Record that a running attempt has produced its first output.

        From then on the record counts as decoding, not as pending prefill,
        in the load that admission gives the policy and that snapshots report.
        If the policy predicted the first output, it gets the actual wait.
        state_seq does not advance: no receipt or outcome refers to a first
        output, and a later snapshot, read under the same lock, sees it anyway.
        """
        with self._lock:
            record = self._attempts[attempt_id]
            record.first_output_ns = monotonic_ns()
            if record.prediction is not None:
                self._policy.record_wait(
                    record.prediction.wait_ns, record.first_output_ns - record.admitted_ns,
                    _budget_ns(record),
                )

    def outcome(self, attempt_id: str) -> ExecutionOutcome | None:
        with self._lock:
            return self._attempts[attempt_id].outcome

    def wait_outcome(
        self, attempt_id: str, timeout: float, *, admission_seq: int | None = None,
    ) -> ExecutionOutcome | None:
        with self._lock:
            record = self._attempts.get(attempt_id)
            if record is None or (
                admission_seq is not None and record.receipt.admission_seq != admission_seq
            ):
                return None
        record.response_ready.wait(timeout)
        with self._lock:
            return record.outcome

    def _release_slot(self, record: _Record) -> None:
        # Refill the slot from the queue before a new admission can take it.
        self._slots.remove(record)
        if self._queue:
            index = self._policy.next_index(self._queued_estimates())
            self._slots.append(self._queue[index])
            del self._queue[index]

    def _record_ended(self, record: _Record, now_ns: int, ending: str) -> None:
        # Only records with a prediction are reported. One that ends without a
        # first output once its deadline has passed was stopped at the
        # deadline, and the policy gets the time it had waited by then as its
        # actual wait. Records with a first output were reported when it came.
        if record.prediction is None:
            return
        if (
            record.first_output_ns is None
            and record.deadline_ns is not None and now_ns >= record.deadline_ns
        ):
            self._policy.record_wait(
                record.prediction.wait_ns, now_ns - record.admitted_ns, _budget_ns(record),
            )
        if self._prediction_log is not None:
            actual_wait_ns = None
            if record.first_output_ns is not None:
                actual_wait_ns = record.first_output_ns - record.admitted_ns
            self._prediction_log.add(PredictionRow(
                record.attempt.attempt_id, record.prediction.wait_ns,
                record.prediction.correction, actual_wait_ns, _budget_ns(record), ending,
            ))

    def _pending_prompt_tokens(self) -> int:
        # Every active record without a first output still needs its prompt
        # prefilled, whether it waits in the queue or holds a slot. A record
        # whose artifact has no prompt adds nothing.
        return sum(
            record.attempt.prompt_tokens or 0
            for record in [*self._slots, *self._queue]
            if record.first_output_ns is None
        )

    def _decoding_count(self) -> int:
        # Slot records that have their first output decode one token per step.
        return sum(record.first_output_ns is not None for record in self._slots)

    def _queued_estimates(self) -> list[RecordEstimate]:
        return [_estimate(record.attempt, record.deadline_ns) for record in self._queue]

    def _retain(self, record: _Record, now_ns: int) -> None:
        # Keep the original RPC's result available through its deadline.
        record.expires_ns = max(now_ns + self._retention_ns, record.deadline_ns or 0)

    def _prune(self, now_ns: int) -> None:
        # Only terminal records have an expiry. Active work is never evicted.
        expired = [key for key, record in self._attempts.items()
                   if record.expires_ns is not None and now_ns >= record.expires_ns]
        for key in expired:
            del self._attempts[key]

    def snapshot(self) -> Snapshot:
        """Read the sequence and every load field together under the lock."""
        with self._lock:
            now_ns = monotonic_ns()
            self._prune(now_ns)
            # Each sample gets a new sequence, even if the queue is unchanged.
            self._state_seq += 1
            running_work = sum(_remaining_work_ns(record, now_ns) for record in self._slots)
            return Snapshot(
                worker_id=self._worker_id,
                worker_session=self._worker_session,
                state_seq=self._state_seq,
                running_count=len(self._slots),
                queued_count=len(self._queue),
                queued_work_ns=sum(r.attempt.estimated_work_ns for r in self._queue),
                remaining_running_work_ns=running_work,
                pending_prompt_tokens=self._pending_prompt_tokens(),
                decoding_count=self._decoding_count(),
                wait_correction=(
                    self._policy.correction()
                    if isinstance(self._policy, TokenBudgetDeadline) else 1.0
                ),
            )
