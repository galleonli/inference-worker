"""How long one engine step takes, as a function of what the step processes.

This module imports nothing from the worker, so both the policies and the
llm-v1 artifact can use it without an import cycle.
"""

from dataclasses import dataclass
import json
from pathlib import Path


STEP_MODEL_FIELDS = ("step_base_ns", "ns_per_decoding_sequence", "ns_per_prefill_token")


@dataclass(frozen=True)
class StepModel:
    """Duration of one engine step, fitted on one GPU with the engine's default flags.

    A step decodes one token for each running sequence that already has its
    first token, and prefills up to the step's remaining token budget of
    waiting prompts. It takes step_base_ns, plus ns_per_decoding_sequence for
    each decoding sequence, plus ns_per_prefill_token for each prompt token
    it prefills.
    """
    step_base_ns: float
    ns_per_decoding_sequence: float
    ns_per_prefill_token: float

    @classmethod
    def load(cls, path: Path) -> "StepModel":
        """Read the three parameters from a JSON object; other keys are ignored.

        Raises ValueError if a parameter is missing, not a number, or negative.
        """
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError("the step model must be a JSON object")
        for name in STEP_MODEL_FIELDS:
            value = data.get(name)
            if type(value) not in (int, float) or not 0 <= value < float("inf"):
                raise ValueError(f"{name} must be a nonnegative number")
        return cls(*(float(data[name]) for name in STEP_MODEL_FIELDS))

    def step_ns(self, decoding_count: int, prefill_tokens: int) -> int:
        """Return the estimated duration of a step with this many decodes and prompt tokens."""
        return round(
            self.step_base_ns
            + self.ns_per_decoding_sequence * decoding_count
            + self.ns_per_prefill_token * prefill_tokens
        )
