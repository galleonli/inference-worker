import unittest

from src.worker.policy import Load, Prediction, RecordEstimate, TokenBudgetDeadline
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
        self.policy = TokenBudgetDeadline(2, STEP_MODEL, tokens_per_step=300, calibrate=False)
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

    def test_accepted_candidate_carries_its_uncorrected_predicted_wait(self):
        decision = self.policy.decide(load(150, 200), candidate(50))

        self.assertEqual(decision.prediction, Prediction(2 * self.step_ns, 1.0))


# Every sample below has a 2 s budget and a 1.5 s predicted wait, which qualifies.
BUDGET_NS = 2_000_000_000
PREDICTED_NS = 1_500_000_000


def add_samples(policy, *ratios):
    for ratio in ratios:
        policy.record_wait(PREDICTED_NS, round(ratio * PREDICTED_NS), BUDGET_NS)


class CalibrationTests(unittest.TestCase):
    def setUp(self):
        self.policy = TokenBudgetDeadline(2, STEP_MODEL, tokens_per_step=300, calibrate=True)

    def test_correction_is_one_until_there_are_sixteen_samples(self):
        add_samples(self.policy, *[1.5] * 15)
        before = self.policy.correction()
        add_samples(self.policy, 1.5)

        self.assertEqual((before, self.policy.correction()), (1.0, 1.5))

    def test_correction_is_the_nearest_rank_ninetieth_percentile(self):
        # Twenty ratios 1.01 to 1.20: rank ceil(0.9 * 20) = 18 is 1.18.
        add_samples(self.policy, *[1 + index / 100 for index in range(1, 21)])

        self.assertAlmostEqual(self.policy.correction(), 1.18)

    def test_correction_is_never_below_one(self):
        add_samples(self.policy, *[0.8] * 16)

        self.assertEqual(self.policy.correction(), 1.0)

    def test_only_the_latest_sixty_four_samples_count(self):
        add_samples(self.policy, *[3.0] * 64, *[1.1] * 64)

        self.assertAlmostEqual(self.policy.correction(), 1.1)

    def test_records_without_a_deadline_are_not_samples(self):
        for _ in range(16):
            self.policy.record_wait(PREDICTED_NS, 2 * PREDICTED_NS, None)

        self.assertEqual(self.policy.correction(), 1.0)

    def test_predictions_under_half_the_budget_are_not_samples(self):
        half = BUDGET_NS // 2
        for _ in range(16):
            self.policy.record_wait(half - 1, 2 * half, BUDGET_NS)
        below_half = self.policy.correction()
        for _ in range(16):
            self.policy.record_wait(half, 2 * half, BUDGET_NS)

        self.assertEqual((below_half, self.policy.correction()), (1.0, 2.0))

    def test_without_calibration_the_correction_stays_one(self):
        policy = TokenBudgetDeadline(2, STEP_MODEL, tokens_per_step=300, calibrate=False)

        add_samples(policy, *[1.5] * 64)

        self.assertEqual(policy.correction(), 1.0)

    def test_admission_judges_the_corrected_wait(self):
        add_samples(self.policy, *[1.5] * 16)
        # 150 pending + 50 own tokens at 100 per step: two 35 ms steps.
        predicted_ns = 2 * 35_000_000
        deadline_ns = 1_000 + round(1.5 * predicted_ns)

        on_time = self.policy.decide(load(150, 200), candidate(50, deadline_ns))
        late = self.policy.decide(load(150, 200), candidate(50, deadline_ns - 1))

        self.assertEqual(on_time.prediction, Prediction(predicted_ns, 1.5))
        self.assertIsNone(on_time.rejection)
        self.assertEqual(late.rejection, "DEADLINE_INFEASIBLE")


if __name__ == "__main__":
    unittest.main()
