"""One test per scheduling rule of EngineSim."""

import unittest

from bench.sim.engine import EngineSim
from bench.sim.engine_cost import EngineCost


# A step takes 1000 ns, plus 10 per decoding request, 1 per prompt token and
# 2 per context token, so each term shows up in the duration.
COST = EngineCost(1_000, 10, 0, 1, 2)
NO_DEADLINE = 10**18


def engine(max_num_batched_tokens=100, max_num_seqs=8, max_num_queued_tokens=None):
    return EngineSim(COST, max_num_batched_tokens, max_num_seqs, max_num_queued_tokens)


class EngineSimTests(unittest.TestCase):
    def test_first_step_starts_on_arrival_and_lasts_the_cost_of_its_prefill(self):
        sim = engine()
        sim.submit("a", 500, prompt_tokens=30, output_tokens=3, deadline_ns=NO_DEADLINE)

        step = sim.step()

        self.assertEqual((step.start_ns, step.end_ns), (500, 500 + 1_000 + 30))
        self.assertEqual(step.first_tokens, ["a"])

    def test_decoding_requests_take_budget_first_and_set_the_context(self):
        sim = engine(max_num_batched_tokens=10)
        sim.submit("a", 0, prompt_tokens=4, output_tokens=5, deadline_ns=NO_DEADLINE)
        sim.step()
        sim.submit("b", sim.next_step_ns(), prompt_tokens=20, output_tokens=5,
                   deadline_ns=NO_DEADLINE)

        step = sim.step()

        # a decodes with a context of 4 prompt + 1 generated token, leaving 9 for b.
        self.assertEqual((step.decoding_count, step.prefill_tokens, step.context_tokens),
                         (1, 9, 5))
        self.assertEqual(step.end_ns - step.start_ns, 1_000 + 10 + 9 + 2 * 5)

    def test_prefill_budget_goes_in_arrival_order_and_may_split_a_prompt(self):
        sim = engine(max_num_batched_tokens=50)
        sim.submit("a", 0, prompt_tokens=30, output_tokens=2, deadline_ns=NO_DEADLINE)
        sim.submit("b", 0, prompt_tokens=30, output_tokens=2, deadline_ns=NO_DEADLINE)

        first = sim.step()
        second = sim.step()

        # a takes 30, b the remaining 20; b finishes its last 10 in the next step.
        self.assertEqual((first.prefill_tokens, first.first_tokens), (50, ["a"]))
        self.assertEqual((second.prefill_tokens, second.first_tokens), (10, ["b"]))

    def test_at_most_max_num_seqs_requests_take_part_in_a_step(self):
        sim = engine(max_num_batched_tokens=100, max_num_seqs=2)
        for name in "abc":
            sim.submit(name, 0, prompt_tokens=5, output_tokens=3, deadline_ns=NO_DEADLINE)

        first = sim.step()
        second = sim.step()

        self.assertEqual(first.first_tokens, ["a", "b"])
        # a and b decode and fill both seats, so c still waits.
        self.assertEqual((second.decoding_count, second.prefill_tokens), (2, 0))

    def test_decoding_requests_get_a_token_per_step_until_finished(self):
        sim = engine()
        sim.submit("a", 0, prompt_tokens=5, output_tokens=3, deadline_ns=NO_DEADLINE)

        steps = [sim.step() for _ in range(3)]

        self.assertEqual([step.first_tokens for step in steps], [["a"], [], []])
        self.assertEqual([step.finished for step in steps], [[], [], ["a"]])
        self.assertIsNone(sim.next_step_ns())

    def test_a_request_with_one_output_token_finishes_with_its_first_token(self):
        sim = engine()
        sim.submit("a", 0, prompt_tokens=5, output_tokens=1, deadline_ns=NO_DEADLINE)

        step = sim.step()

        self.assertEqual((step.first_tokens, step.finished), (["a"], ["a"]))
        self.assertIsNone(sim.next_step_ns())

    def test_a_request_arriving_during_a_step_joins_the_next_one(self):
        sim = engine()
        sim.submit("a", 0, prompt_tokens=5, output_tokens=3, deadline_ns=NO_DEADLINE)
        first = sim.step()
        sim.submit("b", first.end_ns - 1, prompt_tokens=5, output_tokens=3,
                   deadline_ns=NO_DEADLINE)

        second = sim.step()

        self.assertEqual(second.start_ns, first.end_ns)
        self.assertEqual(second.first_tokens, ["b"])

    def test_an_idle_engine_starts_when_the_next_request_arrives(self):
        sim = engine()
        sim.submit("a", 0, prompt_tokens=5, output_tokens=1, deadline_ns=NO_DEADLINE)
        sim.step()

        sim.submit("b", 1_000_000, prompt_tokens=5, output_tokens=1, deadline_ns=NO_DEADLINE)

        self.assertEqual(sim.next_step_ns(), 1_000_000)

    def test_a_waiting_request_past_its_deadline_is_given_up_before_the_step(self):
        sim = engine(max_num_seqs=1)
        sim.submit("a", 0, prompt_tokens=5, output_tokens=10, deadline_ns=NO_DEADLINE)
        sim.submit("b", 0, prompt_tokens=5, output_tokens=2, deadline_ns=2_000)
        steps = [sim.step() for _ in range(3)]

        # a holds the only seat; b's deadline passes while it waits.
        self.assertEqual([step.given_up for step in steps], [[], [], ["b"]])
        self.assertEqual(steps[2].prefill_tokens, 0)

    def test_prefill_done_for_a_late_request_is_not_returned(self):
        sim = engine(max_num_batched_tokens=10)
        sim.submit("a", 0, prompt_tokens=15, output_tokens=2, deadline_ns=1_500)

        first = sim.step()
        second = sim.step()

        # The second step completes the prompt but ends after the deadline, so
        # a is given up then, and both steps still paid for its tokens.
        self.assertEqual((first.prefill_tokens, second.prefill_tokens), (10, 5))
        self.assertEqual((second.first_tokens, second.given_up), ([], ["a"]))
        self.assertIsNone(sim.next_step_ns())

    def test_a_first_token_exactly_at_the_deadline_counts(self):
        sim = engine()
        sim.submit("a", 0, prompt_tokens=5, output_tokens=2, deadline_ns=1_005)

        step = sim.step()

        self.assertEqual((step.end_ns, step.first_tokens), (1_005, ["a"]))

    def test_queued_tokens_count_whole_prompts_still_in_prefill(self):
        sim = engine(max_num_batched_tokens=10, max_num_queued_tokens=30)
        self.assertTrue(sim.submit("a", 0, prompt_tokens=25, output_tokens=2,
                                   deadline_ns=NO_DEADLINE))
        sim.step()

        # a is partly prefilled but still counts all 25 tokens; b's own 40 are
        # not added, so b is accepted with 25 queued.
        accepted_b = sim.submit("b", sim.next_step_ns(), prompt_tokens=40, output_tokens=2,
                                deadline_ns=NO_DEADLINE)
        refused_c = sim.submit("c", sim.next_step_ns(), prompt_tokens=1, output_tokens=2,
                               deadline_ns=NO_DEADLINE)

        self.assertTrue(accepted_b)
        self.assertFalse(refused_c)

    def test_a_request_leaves_the_queued_tokens_with_its_first_token(self):
        sim = engine(max_num_queued_tokens=30)
        sim.submit("a", 0, prompt_tokens=30, output_tokens=5, deadline_ns=NO_DEADLINE)
        refused = sim.submit("b", 0, prompt_tokens=1, output_tokens=2, deadline_ns=NO_DEADLINE)
        sim.step()

        accepted = sim.submit("c", sim.next_step_ns(), prompt_tokens=1, output_tokens=2,
                              deadline_ns=NO_DEADLINE)

        self.assertEqual((refused, accepted), (False, True))

    def test_a_request_past_its_deadline_leaves_the_queued_tokens(self):
        sim = engine(max_num_seqs=1, max_num_queued_tokens=10)
        sim.submit("a", 0, prompt_tokens=5, output_tokens=100, deadline_ns=NO_DEADLINE)
        sim.step()
        sim.submit("b", sim.next_step_ns(), prompt_tokens=10, output_tokens=2,
                   deadline_ns=sim.next_step_ns() + 1)
        sim.step()

        # b waits behind a and passes its deadline before the next step removes it.
        accepted = sim.submit("c", sim.next_step_ns(), prompt_tokens=1, output_tokens=2,
                              deadline_ns=NO_DEADLINE)

        self.assertTrue(accepted)

    def test_times_are_integer_nanoseconds(self):
        sim = EngineSim(EngineCost(1_000.6, 0.5, 0, 1.25, 0), 100, 8)
        sim.submit("a", 0, prompt_tokens=3, output_tokens=2, deadline_ns=NO_DEADLINE)

        step = sim.step()

        self.assertIsInstance(step.end_ns, int)
        self.assertEqual(step.end_ns, round(1_000.6 + 1.25 * 3))


if __name__ == "__main__":
    unittest.main()
