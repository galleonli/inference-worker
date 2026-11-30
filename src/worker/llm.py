"""The llm-v1 artifact: requests served by an LLM engine, and their estimates.

An llm-v1 payload is the JSON object {"prompt_tokens": int, "output_tokens": int}.
The engine receives exactly prompt_tokens prompt tokens and generates exactly
output_tokens tokens.
"""

from collections.abc import Callable
from dataclasses import asdict, dataclass
import json
from pathlib import Path

from .state import Attempt, ExecutionLimits


LLM_ARTIFACT_ID = "llm-v1"
# Longer than the context window of any model this worker targets.
MAX_TOKENS = 131_072
LATENCY_MODEL_FIELDS = ("prefill_ns_per_prompt_token", "prefill_base_ns", "ns_per_output_token")


@dataclass(frozen=True)
class LatencyModel:
    """Engine latency fitted on one GPU at the worker's slot count.

    Prefill, which ends with the first output token, takes
    prefill_ns_per_prompt_token * prompt_tokens + prefill_base_ns. Each
    further output token takes ns_per_output_token.
    """
    prefill_ns_per_prompt_token: float
    prefill_base_ns: float
    ns_per_output_token: float

    @classmethod
    def load(cls, path: Path) -> "LatencyModel":
        """Read the three parameters from a JSON object; other keys are ignored.

        Raises ValueError if a parameter is missing, not a number, or negative.
        """
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError("the latency model must be a JSON object")
        for name in LATENCY_MODEL_FIELDS:
            value = data.get(name)
            if type(value) not in (int, float) or not 0 <= value < float("inf"):
                raise ValueError(f"{name} must be a nonnegative number")
        return cls(*(float(data[name]) for name in LATENCY_MODEL_FIELDS))

    def first_token_ns(self, prompt_tokens: int) -> int:
        """Return the estimated time from start to the first output token."""
        return round(self.prefill_ns_per_prompt_token * prompt_tokens + self.prefill_base_ns)

    def slot_ns(self, prompt_tokens: int, output_tokens: int) -> int:
        """Return the estimated time a request holds its slot, start to last token."""
        # The first output token comes from prefill; each of the rest is one decode step.
        decode_ns = round(self.ns_per_output_token * (output_tokens - 1))
        return self.first_token_ns(prompt_tokens) + decode_ns


@dataclass(frozen=True)
class LlmRequest:
    prompt_tokens: int
    output_tokens: int


def decode_request(payload: bytes) -> LlmRequest:
    """Parse an llm-v1 payload. Raises ValueError if it is malformed."""
    data = json.loads(payload)
    if not isinstance(data, dict) or set(data) != {"prompt_tokens", "output_tokens"}:
        raise ValueError("expected exactly prompt_tokens and output_tokens")
    for name, value in data.items():
        if type(value) is not int or not 1 <= value <= MAX_TOKENS:
            raise ValueError(f"{name} must be an integer between 1 and {MAX_TOKENS}")
    return LlmRequest(data["prompt_tokens"], data["output_tokens"])


@dataclass(frozen=True)
class LlmArtifact:
    """How a worker serves llm-v1: estimates from a latency model, execution by an engine."""
    latency_model: LatencyModel
    # Runs one attempt and returns its result; it stops early at the limits.
    execute: Callable[[Attempt, ExecutionLimits], bytes]
    # When set, the slot estimate uses this output length instead of the request's,
    # as a worker that cannot know the output length in advance would.
    assumed_output_tokens: int | None = None

    def estimate_ns(self, request: LlmRequest) -> tuple[int, int]:
        """Return the estimated slot time and time to the first token."""
        output_tokens = request.output_tokens
        if self.assumed_output_tokens is not None:
            output_tokens = self.assumed_output_tokens
        return (
            self.latency_model.slot_ns(request.prompt_tokens, output_tokens),
            self.latency_model.first_token_ns(request.prompt_tokens),
        )


@dataclass(frozen=True)
class LlmResult:
    """What the engine executor measured. Times are from the start of execution."""
    first_token_ns: int
    last_token_ns: int
    output_tokens: int

    def encode(self) -> bytes:
        return json.dumps(asdict(self)).encode()

    @classmethod
    def decode(cls, data: bytes) -> "LlmResult":
        """Parse an encoded result. Raises ValueError if it is malformed."""
        fields = json.loads(data)
        names = {"first_token_ns", "last_token_ns", "output_tokens"}
        if not isinstance(fields, dict) or set(fields) != names:
            raise ValueError(f"expected exactly {sorted(names)}")
        if not all(type(value) is int and value >= 0 for value in fields.values()):
            raise ValueError("result fields must be nonnegative integers")
        result = cls(**fields)
        if result.last_token_ns < result.first_token_ns or result.output_tokens < 1:
            raise ValueError("the last token precedes the first, or there are no tokens")
        return result
