import hashlib
import json
from threading import Event
from time import monotonic_ns
import unittest

import grpc

from src.worker.generated import worker_pb2 as pb
from src.worker.generated import worker_pb2_grpc as rpc
from src.worker.llm import LatencyModel, LlmArtifact, LlmRequest, decode_request
from src.worker.policy import TokenBudgetDeadline
from src.worker.server import WorkerServer
from src.worker.step_model import StepModel


MODEL = LatencyModel(
    prefill_ns_per_prompt_token=10_000, prefill_base_ns=1_000_000, ns_per_output_token=2_000_000,
)


def llm_request(attempt_id, prompt_tokens=100, output_tokens=5, budget_ns=5_000_000_000):
    payload = json.dumps({"prompt_tokens": prompt_tokens, "output_tokens": output_tokens}).encode()
    return pb.ExecuteRequest(
        worker_id="worker-1", expected_worker_session=1,
        identity=pb.AttemptIdentity(
            request_id=f"request-{attempt_id}", attempt_id=attempt_id,
            gateway_session="gateway-1", artifact_id="llm-v1",
            input_sha256=hashlib.sha256(payload).digest(),
        ),
        payload=payload, remaining_budget_ns=budget_ns,
    )


class RecordingEngine:
    """Records each attempt and its limits, and returns a fixed result."""

    def __init__(self, wait_for_deadline=False):
        self.calls = []
        self.wait_for_deadline = wait_for_deadline
        self.returned_ns = None

    def __call__(self, attempt, limits):
        self.calls.append((attempt, limits))
        if self.wait_for_deadline:
            # Finish only after the first-token deadline has passed.
            never_set = Event()
            while monotonic_ns() < limits.deadline_ns:
                never_set.wait((limits.deadline_ns - monotonic_ns()) / 1_000_000_000)
        self.returned_ns = monotonic_ns()
        return b"engine-result"


class PayloadTests(unittest.TestCase):
    def test_decodes_prompt_and_output_tokens(self):
        request = decode_request(b'{"prompt_tokens": 472, "output_tokens": 18}')

        self.assertEqual(request, LlmRequest(472, 18))

    def test_malformed_payloads_are_rejected(self):
        for payload in (
            b'{"prompt_tokens": 1}',
            b'{"prompt_tokens": 1, "output_tokens": 0}',
            b'{"prompt_tokens": 1, "output_tokens": 1, "text": "x"}',
            b'{"prompt_tokens": true, "output_tokens": 1}',
            b'{"prompt_tokens": 1, "output_tokens": 131073}',
            b'[1, 2]',
        ):
            with self.subTest(payload=payload), self.assertRaises(ValueError):
                decode_request(payload)


class EstimateTests(unittest.TestCase):
    def test_estimates_use_the_request_output_length(self):
        artifact = LlmArtifact(MODEL, execute=RecordingEngine())

        slot_ns, first_token_ns = artifact.estimate_ns(LlmRequest(100, 5))

        self.assertEqual(first_token_ns, 2_000_000)
        self.assertEqual(slot_ns, 2_000_000 + 4 * 2_000_000)

    def test_assumed_output_length_replaces_the_request_output_length(self):
        artifact = LlmArtifact(MODEL, execute=RecordingEngine(), assumed_output_tokens=51)

        slot_ns, first_token_ns = artifact.estimate_ns(LlmRequest(100, 5))

        self.assertEqual(first_token_ns, 2_000_000)
        self.assertEqual(slot_ns, 2_000_000 + 50 * 2_000_000)


class LlmServerTests(unittest.TestCase):
    def start(self, llm, policy=None):
        server = WorkerServer("127.0.0.1:0", llm=llm, policy=policy)
        server.start()
        self.addCleanup(server.stop)
        channel = grpc.insecure_channel(f"127.0.0.1:{server.port}")
        self.addCleanup(channel.close)
        return rpc.WorkerServiceStub(channel)

    def test_llm_artifact_is_unavailable_without_an_engine(self):
        stub = self.start(llm=None)

        messages = list(stub.Execute(llm_request("a"), timeout=5))

        self.assertEqual(messages[0].rejection.reason, pb.ARTIFACT_UNAVAILABLE)

    def test_llm_attempt_runs_on_the_engine_with_model_estimates(self):
        engine = RecordingEngine()
        stub = self.start(LlmArtifact(MODEL, execute=engine))

        admission, outcome = list(stub.Execute(llm_request("a"), timeout=5))

        self.assertEqual(admission.admission.receipt.estimated_work_ns, 10_000_000)
        self.assertEqual(admission.admission.receipt.profile_id, "llm-v1-latency-model")
        self.assertEqual(outcome.outcome.code, pb.SUCCESS)
        self.assertEqual(outcome.outcome.output, b"engine-result")
        attempt, limits = engine.calls[0]
        self.assertEqual((attempt.estimated_work_ns, attempt.estimated_first_token_ns),
                         (10_000_000, 2_000_000))
        self.assertIsInstance(limits.cancel_event, Event)
        self.assertIsNotNone(limits.deadline_ns)

    def test_llm_attempt_may_finish_after_its_first_token_deadline(self):
        engine = RecordingEngine(wait_for_deadline=True)
        stub = self.start(LlmArtifact(MODEL, execute=engine))

        messages = list(stub.Execute(llm_request("a", budget_ns=50_000_000), timeout=5))

        self.assertEqual(messages[-1].outcome.code, pb.SUCCESS)
        attempt, limits = engine.calls[0]
        self.assertGreaterEqual(engine.returned_ns, limits.deadline_ns)

    def test_invalid_llm_payload_is_rejected(self):
        stub = self.start(LlmArtifact(MODEL, execute=RecordingEngine()))

        messages = list(stub.Execute(llm_request("a", output_tokens=0), timeout=5))

        self.assertEqual(messages[0].rejection.reason, pb.INVALID_INPUT)

    def test_token_budget_worker_rejects_requests_without_a_prompt(self):
        policy = TokenBudgetDeadline(
            4, StepModel(1_000_000, 0, 0), tokens_per_step=256, calibrate=False,
        )
        stub = self.start(LlmArtifact(MODEL, execute=RecordingEngine()), policy)
        payload = b'{"work_ns": 1}'
        request = pb.ExecuteRequest(
            worker_id="worker-1", expected_worker_session=1,
            identity=pb.AttemptIdentity(
                request_id="request-a", attempt_id="a", gateway_session="gateway-1",
                artifact_id="synthetic-v1", input_sha256=hashlib.sha256(payload).digest(),
            ),
            payload=payload, remaining_budget_ns=5_000_000_000,
        )

        messages = list(stub.Execute(request, timeout=5))

        self.assertEqual(messages[0].rejection.reason, pb.INVALID_INPUT)

    def test_snapshot_lists_both_artifacts(self):
        stub = self.start(LlmArtifact(MODEL, execute=RecordingEngine()))

        snapshot = stub.GetWorkerState(pb.GetWorkerStateRequest(
            worker_id="worker-1", expected_worker_session=1,
            gateway_session="gateway-1", poll_id="poll-1",
        ), timeout=5)

        self.assertEqual(
            [(artifact.artifact_id, artifact.profile_id) for artifact in snapshot.artifacts],
            [("synthetic-v1", "synthetic-v1-work-ns"), ("llm-v1", "llm-v1-latency-model")],
        )


if __name__ == "__main__":
    unittest.main()
