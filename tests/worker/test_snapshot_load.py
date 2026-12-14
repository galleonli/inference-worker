"""The prompt, decoding and correction fields a snapshot reports."""

import unittest

from src.worker.generated import worker_pb2 as pb
from src.worker.policy import BoundedFifo, TokenBudgetDeadline
from src.worker.server import WorkerService
from src.worker.state import Attempt, WorkerState
from src.worker.step_model import StepModel


def llm_attempt(attempt_id, prompt_tokens):
    return Attempt(
        f"request-{attempt_id}", attempt_id, "gateway-1", "llm-v1", b"{}", 10,
        prompt_tokens=prompt_tokens,
    )


def token_budget(calibrate):
    return TokenBudgetDeadline(
        8, StepModel(1_000_000, 0, 0), tokens_per_step=256, calibrate=calibrate,
    )


class SnapshotLoadTests(unittest.TestCase):
    def test_pending_and_decoding_follow_first_outputs(self):
        state = WorkerState("worker-1", 1, 8, slots=1, policy=BoundedFifo(8))
        state.admit(llm_attempt("a", 100), 1)
        state.admit(llm_attempt("b", 40), 1)
        state.start()
        before = state.snapshot()

        state.execution_limits("a").first_output()
        after = state.snapshot()

        self.assertEqual((before.pending_prompt_tokens, before.decoding_count), (140, 0))
        # b still waits in the queue, so its prompt is still pending.
        self.assertEqual((after.pending_prompt_tokens, after.decoding_count), (40, 1))

    def test_snapshot_counts_every_admission_its_sequence_covers(self):
        state = WorkerState("worker-1", 1, 8, slots=2, policy=BoundedFifo(8))
        receipt = state.admit(llm_attempt("a", 100), 1)

        snapshot = state.snapshot()

        self.assertLessEqual(receipt.admission_seq, snapshot.state_seq)
        self.assertEqual(snapshot.pending_prompt_tokens, 100)

    def test_correction_is_one_for_policies_without_one(self):
        state = WorkerState("worker-1", 1, 8, policy=BoundedFifo(8))

        self.assertEqual(state.snapshot().wait_correction, 1.0)

    def test_correction_is_one_before_calibration_has_samples(self):
        state = WorkerState("worker-1", 1, 8, policy=token_budget(calibrate=True))

        self.assertEqual(state.snapshot().wait_correction, 1.0)

    def test_correction_follows_the_policy(self):
        policy = token_budget(calibrate=True)
        for _ in range(16):
            # Predicted 1 s of a 1 s budget, actual 3 s.
            policy.record_wait(1_000_000_000, 3_000_000_000, 1_000_000_000)
        state = WorkerState("worker-1", 1, 8, policy=policy)

        self.assertEqual(state.snapshot().wait_correction, 3.0)


class SnapshotRpcTests(unittest.TestCase):
    def test_rpc_carries_the_new_fields(self):
        policy = token_budget(calibrate=True)
        for _ in range(16):
            policy.record_wait(1_000_000_000, 2_000_000_000, 1_000_000_000)
        state = WorkerState("worker-1", 1, 8, slots=1, policy=policy)
        state.admit(llm_attempt("a", 100), 1)
        state.admit(llm_attempt("b", 40), 1)
        state.start()
        state.execution_limits("a").first_output()
        service = WorkerService(state, "worker-1", 1, execute_streams=1)

        # A valid request never touches the context, which is only used to abort.
        snapshot = service.GetWorkerState(
            pb.GetWorkerStateRequest(
                worker_id="worker-1", expected_worker_session=1,
                poll_id="poll-1", gateway_session="gateway-1",
            ),
            context=None,
        )

        self.assertEqual(snapshot.pending_prompt_tokens, 40)
        self.assertEqual(snapshot.decoding_count, 1)
        self.assertEqual(snapshot.wait_correction, 2.0)


if __name__ == "__main__":
    unittest.main()
