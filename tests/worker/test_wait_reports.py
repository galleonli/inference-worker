"""How the state reports a predicted record's actual wait to the policy."""

from time import monotonic_ns, sleep
import unittest

from src.worker.policy import Decision, Prediction
from src.worker.state import Attempt, WorkerState


PREDICTION = Prediction(wait_ns=1_000_000_000, correction=1.25)


class PredictingPolicy:
    """Accepts everything with PREDICTION and keeps every reported wait."""

    queue_capacity = 8
    needs_prompt_tokens = True

    def __init__(self):
        self.waits = []

    def decide(self, load, candidate):
        return Decision(None, PREDICTION)

    def record_wait(self, predicted_wait_ns, actual_wait_ns, budget_ns):
        self.waits.append((predicted_wait_ns, actual_wait_ns, budget_ns))

    def next_index(self, queued):
        return 0


def llm_attempt(attempt_id):
    return Attempt(f"request-{attempt_id}", attempt_id, "gateway-1", "llm-v1", b"{}", 10,
                   prompt_tokens=10)


class WaitReportTests(unittest.TestCase):
    def setUp(self):
        self.policy = PredictingPolicy()
        self.state = WorkerState("worker-1", 1, 8, slots=2, policy=self.policy)

    def admit(self, attempt_id, deadline_ns):
        before_ns = monotonic_ns()
        self.state.admit_with_status(llm_attempt(attempt_id), 1, deadline_ns=deadline_ns)
        return before_ns

    def test_first_output_reports_the_wait_since_admission(self):
        deadline_ns = monotonic_ns() + 10_000_000_000
        before_admission_ns = self.admit("a", deadline_ns)
        self.state.start()

        self.state.execution_limits("a").first_output()
        after_first_output_ns = monotonic_ns()

        [(predicted, actual, budget)] = self.policy.waits
        self.assertEqual(predicted, PREDICTION.wait_ns)
        self.assertLessEqual(actual, after_first_output_ns - before_admission_ns)
        self.assertLessEqual(budget, deadline_ns - before_admission_ns)
        self.assertGreater(budget, 0)

    def test_record_stopped_at_its_deadline_reports_the_time_it_waited(self):
        self.admit("a", monotonic_ns() + 1_000_000)
        self.state.start()
        sleep(0.005)

        self.state.finish("a", error="no token arrived by the first-token deadline")

        [(_, actual, budget)] = self.policy.waits
        self.assertGreaterEqual(actual, budget)

    def test_record_expired_before_it_started_reports_the_time_it_waited(self):
        self.admit("a", monotonic_ns() + 1_000_000)
        sleep(0.005)

        self.assertIsNone(self.state.start())

        [(_, actual, budget)] = self.policy.waits
        self.assertGreaterEqual(actual, budget)

    def test_record_ending_before_its_deadline_without_output_reports_nothing(self):
        self.admit("a", monotonic_ns() + 10_000_000_000)
        self.state.start()

        self.state.finish("a", error="the RPC ended")

        self.assertEqual(self.policy.waits, [])


if __name__ == "__main__":
    unittest.main()
