"""The prompt tokens and decoding records that admission passes to a policy."""

import unittest

from src.worker.policy import ACCEPT
from src.worker.state import Attempt, WorkerState


class RecordingPolicy:
    """Accepts everything and keeps the load and candidate of each admission."""

    queue_capacity = 8

    def __init__(self):
        self.loads = []
        self.candidates = []

    def decide(self, load, candidate):
        self.loads.append(load)
        self.candidates.append(candidate)
        return ACCEPT

    def next_index(self, queued):
        return 0


def llm_attempt(attempt_id, prompt_tokens):
    return Attempt(
        f"request-{attempt_id}", attempt_id, "gateway-1", "llm-v1", b"{}", 10,
        prompt_tokens=prompt_tokens,
    )


def synthetic_attempt(attempt_id):
    return Attempt(f"request-{attempt_id}", attempt_id, "gateway-1", "v1", b"", 10)


class TokenLoadTests(unittest.TestCase):
    def make_state(self, slots):
        policy = RecordingPolicy()
        state = WorkerState("worker-1", 1, 8, slots=slots, policy=policy)
        return state, policy

    def load_seen_by_next_admission(self, state, policy):
        state.admit(llm_attempt(f"probe-{len(policy.loads)}", 1), 1)
        return policy.loads[-1]

    def test_reserved_and_queued_records_are_pending_prefill(self):
        state, policy = self.make_state(slots=1)
        state.admit(llm_attempt("a", 100), 1)
        state.admit(llm_attempt("b", 40), 1)

        load = self.load_seen_by_next_admission(state, policy)

        self.assertEqual((load.pending_prompt_tokens, load.decoding_count), (140, 0))

    def test_started_record_stays_pending_until_its_first_output(self):
        state, policy = self.make_state(slots=2)
        state.admit(llm_attempt("a", 100), 1)
        state.start()

        load = self.load_seen_by_next_admission(state, policy)

        self.assertEqual((load.pending_prompt_tokens, load.decoding_count), (100, 0))

    def test_first_output_moves_a_record_from_pending_to_decoding(self):
        state, policy = self.make_state(slots=1)
        state.admit(llm_attempt("a", 100), 1)
        state.admit(llm_attempt("b", 40), 1)
        state.start()

        state.execution_limits("a").first_output()
        load = self.load_seen_by_next_admission(state, policy)

        # b still waits in the queue, so its prompt is still pending.
        self.assertEqual((load.pending_prompt_tokens, load.decoding_count), (40, 1))

    def test_first_output_does_not_advance_the_state_sequence(self):
        state, _ = self.make_state(slots=1)
        state.admit(llm_attempt("a", 100), 1)
        state.start()
        before = state.snapshot().state_seq

        state.execution_limits("a").first_output()

        # Only the second snapshot itself advances it.
        self.assertEqual(state.snapshot().state_seq, before + 1)

    def test_finished_record_counts_in_neither(self):
        state, policy = self.make_state(slots=1)
        state.admit(llm_attempt("a", 100), 1)
        state.start()
        state.execution_limits("a").first_output()

        state.finish("a", output=b"")
        load = self.load_seen_by_next_admission(state, policy)

        self.assertEqual((load.pending_prompt_tokens, load.decoding_count), (0, 0))

    def test_records_without_a_prompt_add_no_tokens(self):
        state, policy = self.make_state(slots=2)
        state.admit(synthetic_attempt("a"), 1)

        load = self.load_seen_by_next_admission(state, policy)

        self.assertEqual((load.pending_prompt_tokens, load.decoding_count), (0, 0))

    def test_candidate_estimate_carries_its_prompt_tokens(self):
        state, policy = self.make_state(slots=1)

        state.admit(llm_attempt("a", 75), 1)

        self.assertEqual(policy.candidates[0].prompt_tokens, 75)

    def test_execution_limits_keep_the_deadline_and_cancel_event(self):
        state, _ = self.make_state(slots=1)
        state.admit_with_status(llm_attempt("a", 10), 1, deadline_ns=2**62)

        limits = state.execution_limits("a")

        self.assertEqual(limits.deadline_ns, 2**62)
        self.assertIsNone(limits.cancel_event)


if __name__ == "__main__":
    unittest.main()
