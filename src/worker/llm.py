"""The llm-v1 artifact: latency estimates for requests served by an LLM engine."""

from dataclasses import dataclass
import json
from pathlib import Path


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
