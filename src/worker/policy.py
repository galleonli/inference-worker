"""Admission and queue-order policies for WorkerState.

A policy answers two questions: whether to accept a new attempt, decide(),
and which queued record takes a freed slot, next_index(). WorkerState calls it
while holding the state lock, so a policy only computes. It does no I/O and
never waits.

A policy may also predict when an accepted attempt produces its first output.
It then returns the prediction with its decision, and implements
record_wait(), through which WorkerState reports how long each predicted
record actually waited.

Every policy has a queue_capacity and rejects with OVERLOADED once that many
records wait, so the number of active records never exceeds slots plus
queue_capacity. The server sizes its RPC limits from the same value. Every
policy also says whether it needs_prompt_tokens; the server rejects requests
without a prompt length as invalid input when the policy needs one.
"""

from collections import deque
from dataclasses import dataclass
import heapq
import math

from .step_model import StepModel


@dataclass(frozen=True)
class RecordEstimate:
    """Estimated work and absolute deadline of one record. None means no deadline.

    The deadline is when the record's first output is due, which comes
    estimated_first_token_ns after it starts. None there means the output
    appears only at the end, after estimated_work_ns.
    """
    estimated_work_ns: int
    deadline_ns: int | None
    estimated_first_token_ns: int | None = None
    # Prompt length of an llm-v1 record; None for artifacts without a prompt.
    prompt_tokens: int | None = None

    def first_output_after_ns(self) -> int:
        """Return the estimated time from start to the first output."""
        if self.estimated_first_token_ns is None:
            return self.estimated_work_ns
        return self.estimated_first_token_ns


@dataclass(frozen=True)
class Load:
    """Slots and queue as one admission sees them, read under the state lock."""
    now_ns: int
    free_slot_count: int
    # One entry per held slot. A reserved record counts its full estimate.
    slot_remaining_work_ns: list[int]
    # Waiting records in acceptance order.
    queued: list[RecordEstimate]
    # Prompt tokens of the active records that have no first output yet,
    # queued or holding a slot: the prefill the engine still has to do.
    pending_prompt_tokens: int = 0
    # Records holding a slot that have their first output: each decodes one
    # token per engine step.
    decoding_count: int = 0


@dataclass(frozen=True)
class Prediction:
    """When a policy expects an accepted record's first output, as it stood at admission."""
    # Predicted time from admission to the first output, before any correction.
    wait_ns: int
    # The factor the policy multiplied wait_ns by to judge the deadline.
    correction: float


@dataclass(frozen=True)
class Decision:
    """A policy's answer for one candidate."""
    # None accepts the candidate; otherwise the reason it is rejected.
    rejection: str | None
    # Set only by a policy that predicts the first output.
    prediction: Prediction | None = None


ACCEPT = Decision(None)


class BoundedFifo:
    """Accept while a slot is free or the queue is shorter than queue_capacity.

    Queued records run in acceptance order. This is the default policy.
    """

    needs_prompt_tokens = False

    def __init__(self, queue_capacity: int):
        self.queue_capacity = queue_capacity

    def decide(self, load: Load, candidate: RecordEstimate) -> Decision:
        """Reject with OVERLOADED when the queue is full."""
        if _queue_full(load, self.queue_capacity):
            return Decision("OVERLOADED")
        return ACCEPT

    def next_index(self, queued: list[RecordEstimate]) -> int:
        """Return the index of the queued record that takes a freed slot."""
        return 0


class WorkCapFifo:
    """Bound both the length of the queue and the estimated work waiting in it.

    Queued records run in acceptance order.
    """

    needs_prompt_tokens = False

    def __init__(self, queue_capacity: int, max_queued_work_ns: int):
        self.queue_capacity = queue_capacity
        self.max_queued_work_ns = max_queued_work_ns

    def decide(self, load: Load, candidate: RecordEstimate) -> Decision:
        """Reject with OVERLOADED when the queue is full or would exceed the work cap."""
        if _queue_full(load, self.queue_capacity):
            return Decision("OVERLOADED")
        if load.free_slot_count > 0:
            return ACCEPT
        queued_work_ns = sum(record.estimated_work_ns for record in load.queued)
        if queued_work_ns + candidate.estimated_work_ns > self.max_queued_work_ns:
            return Decision("OVERLOADED")
        return ACCEPT

    def next_index(self, queued: list[RecordEstimate]) -> int:
        """Return the index of the queued record that takes a freed slot."""
        return 0


class DeadlineAware:
    """Accept only if every queued record and the candidate can meet its deadline.

    The check plans earliest-deadline-first execution from the current load,
    using estimates, and requires each planned record's first output to come
    no later than its deadline. Each record still holds its slot for its whole
    estimated work. Freed slots go to the queued record with the earliest
    deadline, which is the order the plan assumed.
    """

    needs_prompt_tokens = False

    def __init__(self, queue_capacity: int):
        self.queue_capacity = queue_capacity

    def decide(self, load: Load, candidate: RecordEstimate) -> Decision:
        """Accept candidate, or reject it with a reason.

        OVERLOADED means the queue is full. DEADLINE_INFEASIBLE means some
        planned record, queued or the candidate, would produce its first
        output after its deadline.
        """
        if _queue_full(load, self.queue_capacity):
            return Decision("OVERLOADED")
        # A min-heap of the times at which each slot becomes free.
        slot_free_ns = [load.now_ns] * load.free_slot_count
        slot_free_ns += [load.now_ns + work for work in load.slot_remaining_work_ns]
        heapq.heapify(slot_free_ns)
        # sorted() is stable: equal deadlines keep acceptance order, and the
        # candidate, accepted last, follows the queued records it ties with.
        planned = sorted(load.queued + [candidate], key=_deadline_order)
        for record in planned:
            start_ns = slot_free_ns[0]
            first_output_ns = start_ns + record.first_output_after_ns()
            if record.deadline_ns is not None and first_output_ns > record.deadline_ns:
                return Decision("DEADLINE_INFEASIBLE")
            heapq.heapreplace(slot_free_ns, start_ns + record.estimated_work_ns)
        return ACCEPT

    def next_index(self, queued: list[RecordEstimate]) -> int:
        """Return the index of the queued record with the earliest deadline."""
        earliest = 0
        for index in range(1, len(queued)):
            # Strictly earlier only, so ties go to the record accepted first.
            if _deadline_order(queued[index]) < _deadline_order(queued[earliest]):
                earliest = index
        return earliest


# Calibration of TokenBudgetDeadline. A sample is one accepted record's actual
# wait for its first output divided by its uncorrected predicted wait.
# Only the most recent this many samples count.
CALIBRATION_WINDOW = 64
# With fewer samples than this the correction stays 1.
CALIBRATION_MIN_SAMPLES = 16
# The correction is this nearest-rank percentile of the samples.
CALIBRATION_PERCENTILE = 0.9
# A record is a sample only if its predicted wait is at least this share of its
# budget. A shorter prediction is mostly fixed overhead, so its ratio says
# little about how far the step model is off.
CALIBRATION_MIN_SHARE_OF_BUDGET = 0.5


def predicted_wait_ns(
    step_model: StepModel, tokens_per_step: int,
    pending_prompt_tokens: int, decoding_count: int, prompt_tokens: int,
) -> int | None:
    """Predict the time until a new prompt's first token, uncorrected.

    The engine runs at most tokens_per_step tokens per step and decodes one
    token for each of decoding_count records first, leaving prefill_room for
    prompts. The new prompt's first token comes once pending_prompt_tokens and
    its own prompt_tokens are prefilled: ceil(sum / prefill_room) steps of
    step_model.step_ns(decoding_count, prefill_room) each. Returns None when
    the decoding records leave no prefill room, so the prompt never starts.
    TokenBudgetDeadline admits with this prediction; the router ranks
    replicas with it.
    """
    prefill_room = tokens_per_step - decoding_count
    if prefill_room <= 0:
        return None
    steps = math.ceil((pending_prompt_tokens + prompt_tokens) / prefill_room)
    return steps * step_model.step_ns(decoding_count, prefill_room)


class TokenBudgetDeadline:
    """Accept only if the engine can prefill the candidate's prompt by its deadline.

    For llm-v1 records, served by an engine that runs at most tokens_per_step
    tokens per step. Each step first decodes one token for every decoding
    record and gives the rest of its budget, prefill_room, to waiting prompts.
    The candidate's first token comes once every prompt accepted before it and
    its own are prefilled, which takes
    ceil((pending_prompt_tokens + candidate prompt) / prefill_room) steps, each
    lasting step_model.step_ns(decoding_count, prefill_room). That is the
    predicted wait, computed by predicted_wait_ns(). The candidate is rejected if admission time plus
    correction() times the predicted wait is after its deadline.

    The prediction assumes that the engine prefills prompts in arrival order
    and that every step uses its whole budget. pending_prompt_tokens counts a
    prompt in full until its first token arrives, even when part of it is
    already prefilled, so the prediction errs late and the policy errs towards
    rejecting. The decoding count is taken as it is now, although records
    finish and start decoding while the candidate waits.

    With calibrate set, the correction follows how late first outputs have
    actually come. WorkerState reports each accepted record's actual wait
    through record_wait(): the time to its first output, or, for a record
    stopped at its deadline without one, the time it had waited by then. The
    correction is max(1, the CALIBRATION_PERCENTILE of the recent actual /
    predicted ratios), and 1 without calibrate or with too few samples.
    Known limit: once the correction exceeds 1 / CALIBRATION_MIN_SHARE_OF_BUDGET,
    that is 2, every accepted record's predicted wait is under half its budget,
    so no new record is a sample and the correction stays where it is.

    The engine queues internally in arrival order, so the worker's own queue
    is used only once every slot is held, and it is served in arrival order.
    """

    needs_prompt_tokens = True

    def __init__(
        self, queue_capacity: int, step_model: StepModel, tokens_per_step: int,
        *, calibrate: bool,
    ):
        self.queue_capacity = queue_capacity
        self.step_model = step_model
        self.tokens_per_step = tokens_per_step
        self.calibrate = calibrate
        self._ratios: deque[float] = deque(maxlen=CALIBRATION_WINDOW)

    def decide(self, load: Load, candidate: RecordEstimate) -> Decision:
        """Accept candidate with its predicted wait, or reject it with a reason.

        OVERLOADED means the queue is full. DEADLINE_INFEASIBLE means the
        decoding records leave no budget for prefill, or the candidate's
        corrected predicted first token is after its deadline.
        """
        if _queue_full(load, self.queue_capacity):
            return Decision("OVERLOADED")
        wait_ns = predicted_wait_ns(
            self.step_model, self.tokens_per_step,
            load.pending_prompt_tokens, load.decoding_count, candidate.prompt_tokens,
        )
        if wait_ns is None:
            return Decision("DEADLINE_INFEASIBLE")
        prediction = Prediction(wait_ns, self.correction())
        if (
            candidate.deadline_ns is not None
            and load.now_ns + prediction.correction * wait_ns > candidate.deadline_ns
        ):
            return Decision("DEADLINE_INFEASIBLE")
        return Decision(None, prediction)

    def record_wait(
        self, predicted_wait_ns: int, actual_wait_ns: int, budget_ns: int | None,
    ) -> None:
        """Take one accepted record's actual wait as a sample, if it qualifies.

        budget_ns is the record's deadline minus its admission time, None
        without a deadline. Only a record with a deadline whose predicted wait
        is at least CALIBRATION_MIN_SHARE_OF_BUDGET of its budget is a sample.
        """
        if budget_ns is None or predicted_wait_ns < CALIBRATION_MIN_SHARE_OF_BUDGET * budget_ns:
            return
        self._ratios.append(actual_wait_ns / predicted_wait_ns)

    def correction(self) -> float:
        """Return the factor that admission multiplies the predicted wait by."""
        if not self.calibrate or len(self._ratios) < CALIBRATION_MIN_SAMPLES:
            return 1.0
        ranked = sorted(self._ratios)
        percentile = ranked[math.ceil(CALIBRATION_PERCENTILE * len(ranked)) - 1]
        return max(1.0, percentile)

    def next_index(self, queued: list[RecordEstimate]) -> int:
        """Return the index of the queued record that takes a freed slot."""
        return 0


Policy = BoundedFifo | WorkCapFifo | DeadlineAware | TokenBudgetDeadline


def _queue_full(load: Load, queue_capacity: int) -> bool:
    # A new record would have to wait, and queue_capacity records already do.
    return load.free_slot_count == 0 and len(load.queued) >= queue_capacity


def _deadline_order(record: RecordEstimate) -> float:
    # A record without a deadline sorts after every record that has one.
    return math.inf if record.deadline_ns is None else record.deadline_ns
