"""How long one engine step takes, fitted from directly measured steps."""

from dataclasses import dataclass
import json
import math
from pathlib import Path


ENGINE_COST_FIELDS = (
    "base_ns", "ns_per_decoding_sequence", "ns_per_decoding_sequence_squared",
    "ns_per_prefill_token", "ns_per_context_token",
)


@dataclass(frozen=True)
class EngineCost:
    """Duration of one engine step, from bench/step_cost.py measurements on one GPU.

    A step with n decoding requests and prefill_tokens prompt tokens takes
    base_ns + ns_per_decoding_sequence * n + ns_per_decoding_sequence_squared * n**2
    + ns_per_prefill_token * prefill_tokens + ns_per_context_token * context_tokens.
    context_tokens is the sum, over the requests decoding in that step, of
    their prompt length plus the tokens they have generated so far: the
    attention context the step reads. A fitted parameter may be negative.
    """
    base_ns: float
    ns_per_decoding_sequence: float
    ns_per_decoding_sequence_squared: float
    ns_per_prefill_token: float
    ns_per_context_token: float

    @classmethod
    def load(cls, path: Path) -> "EngineCost":
        """Read the five parameters from a JSON object; other keys are ignored.

        Raises ValueError if a parameter is missing or not a finite number.
        """
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError("the engine cost must be a JSON object")
        for name in ENGINE_COST_FIELDS:
            value = data.get(name)
            if type(value) not in (int, float) or not math.isfinite(value):
                raise ValueError(f"{name} must be a finite number")
        return cls(*(float(data[name]) for name in ENGINE_COST_FIELDS))

    def step_ns(self, decoding_count: int, prefill_tokens: int, context_tokens: int) -> int:
        """Return the duration of a step with this many decodes, prompt tokens and context."""
        return round(
            self.base_ns
            + self.ns_per_decoding_sequence * decoding_count
            + self.ns_per_decoding_sequence_squared * decoding_count**2
            + self.ns_per_prefill_token * prefill_tokens
            + self.ns_per_context_token * context_tokens
        )
