"""A step-by-step model of how vLLM schedules requests, timed by an EngineCost.

Time is in integer nanoseconds. The caller submits requests as they arrive
and runs one step at a time; each step reports which requests got their first
token, finished, or were given up. The rules follow vLLM 0.34.0 with chunked
prefill, as far as the replays here exercise them:

- When a step starts, n is the number of decoding requests: those that have
  their first token and are not finished. They each decode one token, and
  max_num_batched_tokens - n is left for prefill.
- That prefill budget goes to the requests still prefilling, in arrival
  order. A request may take only part of what its prompt still needs and
  continue in later steps. At most max_num_seqs requests, decoding ones
  included, take part in one step.
- The step lasts cost.step_ns(n, prefill tokens, context tokens), where the
  context tokens are the decoding requests' prompt lengths plus the tokens
  they have generated.
- When the step ends, every decoding request gets a token. A request whose
  prompt was completed in the step gets its first token and decodes from the
  next step on. A request with all its output tokens is finished.
- A request submitted while a step runs takes part from the next step on.
- A request without its first token by its deadline is given up, as the
  worker closes the engine connection at the deadline. Prefill already done
  for it is not returned: a request whose prompt completes in a step that
  ends after its deadline is given up at the end of that step.
- With max_num_queued_tokens set, a request is refused on arrival, as vLLM
  answers HTTP 503, when the requests still in prefill already hold at least
  that many prompt tokens. vLLM 0.34.0 counts every prefilling request's whole
  prompt, however much of it is done, and does not add the new request's own
  length (AsyncLLM.check_admission, OutputProcessor.get_num_queued_tokens).

KV cache capacity and preemption are not modelled.
"""

from dataclasses import dataclass, field

from bench.sim.engine_cost import EngineCost


@dataclass(eq=False)
class _Request:
    request_id: str
    prompt_tokens: int
    output_tokens: int
    deadline_ns: int
    prefilled_tokens: int = 0
    generated_tokens: int = 0


@dataclass(frozen=True)
class StepOutcome:
    """What one step did. A request given up was given up at its deadline."""
    start_ns: int
    end_ns: int
    decoding_count: int
    prefill_tokens: int
    context_tokens: int
    first_tokens: list[str] = field(default_factory=list)
    finished: list[str] = field(default_factory=list)
    given_up: list[str] = field(default_factory=list)


class EngineSim:
    """One simulated engine. See the module docstring for the scheduling rules."""

    def __init__(
        self, cost: EngineCost, max_num_batched_tokens: int, max_num_seqs: int,
        max_num_queued_tokens: int | None = None,
    ):
        self.cost = cost
        self.max_num_batched_tokens = max_num_batched_tokens
        self.max_num_seqs = max_num_seqs
        self.max_num_queued_tokens = max_num_queued_tokens
        # When the engine is next free to start a step.
        self._free_ns = 0
        # Requests without their first token, in arrival order.
        self._prefilling: list[_Request] = []
        # Requests with their first token and more to generate, in the order they got it.
        self._decoding: list[_Request] = []

    def submit(
        self, request_id: str, now_ns: int, prompt_tokens: int, output_tokens: int,
        deadline_ns: int,
    ) -> bool:
        """Accept a request reaching the engine at now_ns, or return False if vLLM would answer 503.

        An accepted request takes part from the next step on.
        """
        if self.max_num_queued_tokens is not None:
            # A request past its deadline has been given up, even if the next
            # step has not yet removed it.
            queued = sum(
                request.prompt_tokens for request in self._prefilling
                if request.deadline_ns > now_ns
            )
            if queued >= self.max_num_queued_tokens:
                return False
        if self.next_step_ns() is None:
            self._free_ns = max(self._free_ns, now_ns)
        self._prefilling.append(_Request(request_id, prompt_tokens, output_tokens, deadline_ns))
        return True

    def next_step_ns(self) -> int | None:
        """Return when the next step starts, or None if the engine has nothing to do."""
        if not self._prefilling and not self._decoding:
            return None
        return self._free_ns

    def waiting_count(self) -> int:
        """Return how many requests have not yet started prefilling."""
        return sum(request.prefilled_tokens == 0 for request in self._prefilling)

    def step(self) -> StepOutcome:
        """Run the next step and return what it did. The engine must not be idle."""
        start_ns = self._free_ns
        given_up = [r for r in self._prefilling if r.deadline_ns <= start_ns]
        self._prefilling = [r for r in self._prefilling if r.deadline_ns > start_ns]

        decoding_count = len(self._decoding)
        context_tokens = sum(r.prompt_tokens + r.generated_tokens for r in self._decoding)
        budget = self.max_num_batched_tokens - decoding_count
        seats = self.max_num_seqs - decoding_count
        chunks = []
        for request in self._prefilling:
            if budget <= 0 or seats <= 0:
                break
            tokens = min(budget, request.prompt_tokens - request.prefilled_tokens)
            chunks.append((request, tokens))
            budget -= tokens
            seats -= 1
        prefill_tokens = sum(tokens for _, tokens in chunks)
        if decoding_count == 0 and prefill_tokens == 0:
            # Everything left was given up; no step runs.
            return StepOutcome(start_ns, start_ns, 0, 0, 0, given_up=[r.request_id for r in given_up])

        end_ns = start_ns + self.cost.step_ns(decoding_count, prefill_tokens, context_tokens)
        outcome = StepOutcome(
            start_ns, end_ns, decoding_count, prefill_tokens, context_tokens,
            given_up=[r.request_id for r in given_up],
        )
        still_decoding = []
        for request in self._decoding:
            request.generated_tokens += 1
            if request.generated_tokens == request.output_tokens:
                outcome.finished.append(request.request_id)
            else:
                still_decoding.append(request)
        for request, tokens in chunks:
            request.prefilled_tokens += tokens
            if request.prefilled_tokens < request.prompt_tokens:
                continue
            self._prefilling.remove(request)
            if end_ns > request.deadline_ns:
                outcome.given_up.append(request.request_id)
                continue
            request.generated_tokens = 1
            outcome.first_tokens.append(request.request_id)
            if request.output_tokens == 1:
                outcome.finished.append(request.request_id)
            else:
                still_decoding.append(request)
        self._decoding = still_decoding
        self._free_ns = end_ns
        return outcome
