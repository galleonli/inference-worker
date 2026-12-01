import unittest

from src.worker.policy import Load, RecordEstimate, TokenBudgetDeadline
from src.worker.step_model import StepModel


# A step takes 10 ms, plus 0.1 ms per decoding record and 0.05 ms per prompt token.
STEP_MODEL = StepModel(10_000_000, 100_000, 50_000)


def load(pending_prompt_tokens=0, decoding_count=0, *, free_slot_count=1, queued=()):
    return Load(
        now_ns=1_000, free_slot_count=free_slot_count, slot_remaining_work_ns=[],
        queued=list(queued), pending_prompt_tokens=pending_prompt_tokens,
        decoding_count=decoding_count,
    )


def candidate(prompt_tokens, deadline_ns=None):
    return RecordEstimate(10, deadline_ns, prompt_tokens=prompt_tokens)


class TokenBudgetDeadlineTests(unittest.TestCase):
    def setUp(self):
        self.policy = TokenBudgetDeadline(2, STEP_MODEL, tokens_per_step=300)
        # 200 decoding records leave 100 tokens per step for prefill, and a
        # step then takes 10 + 200 * 0.1 + 100 * 0.05 = 35 ms.
        self.step_ns = 35_000_000

    def test_full_queue_is_overloaded(self):
        full = load(free_slot_count=0, queued=[candidate(1), candidate(1)])

        self.assertEqual(self.policy.decide(full, candidate(1)).rejection, "OVERLOADED")

    def test_no_room_for_prefill_is_infeasible_even_without_a_deadline(self):
        decoding_fills_the_budget = load(decoding_count=300)

        reason = self.policy.decide(decoding_fills_the_budget, candidate(1)).rejection

        self.assertEqual(reason, "DEADLINE_INFEASIBLE")

    def test_first_token_exactly_at_the_deadline_is_accepted(self):
        # 150 pending + 50 own tokens at 100 per step: two steps.
        deadline_ns = 1_000 + 2 * self.step_ns

        reason = self.policy.decide(load(150, 200), candidate(50, deadline_ns)).rejection

        self.assertIsNone(reason)

    def test_first_token_one_nanosecond_late_is_infeasible(self):
        deadline_ns = 1_000 + 2 * self.step_ns - 1

        reason = self.policy.decide(load(150, 200), candidate(50, deadline_ns)).rejection

        self.assertEqual(reason, "DEADLINE_INFEASIBLE")

    def test_candidate_without_a_deadline_is_accepted_however_late(self):
        reason = self.policy.decide(load(1_000_000, 200), candidate(50)).rejection

        self.assertIsNone(reason)

    def test_prompt_longer_than_one_step_takes_several_steps(self):
        # 250 tokens at 100 per step: three steps, not two.
        two_steps_ns = 1_000 + 2 * self.step_ns
        three_steps_ns = 1_000 + 3 * self.step_ns

        late = self.policy.decide(load(0, 200), candidate(250, two_steps_ns)).rejection
        on_time = self.policy.decide(load(0, 200), candidate(250, three_steps_ns)).rejection

        self.assertEqual(late, "DEADLINE_INFEASIBLE")
        self.assertIsNone(on_time)

    def test_freed_slot_goes_to_the_first_queued_record(self):
        queued = [candidate(10, deadline_ns=50), candidate(10, deadline_ns=5)]

        self.assertEqual(self.policy.next_index(queued), 0)


if __name__ == "__main__":
    unittest.main()
