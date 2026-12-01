from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from threading import Event
from time import monotonic_ns
import unittest

import grpc

from bench.fake_engine import FakeEngine
from src.worker.engine import PROMPT_TOKEN_IDS, EngineError, ExecutionStopped, VllmExecutor
from src.worker.generated import worker_pb2 as pb
from src.worker.generated import worker_pb2_grpc as rpc
from src.worker.llm import LatencyModel, LlmArtifact
from src.worker.server import WorkerServer
from src.worker.state import Attempt, ExecutionLimits


MODEL_NAME = "test-model"


def llm_attempt(attempt_id, prompt_tokens=20, output_tokens=5):
    payload = json.dumps({"prompt_tokens": prompt_tokens, "output_tokens": output_tokens}).encode()
    return Attempt(f"request-{attempt_id}", attempt_id, "gateway-1", "llm-v1", payload, 0)


def no_limits():
    return ExecutionLimits(deadline_ns=None, cancel_event=Event())


class EngineTestCase(unittest.TestCase):
    def start_engine(self, **settings):
        engine = FakeEngine(**settings)
        engine.start()
        self.addCleanup(engine.stop)
        return engine, VllmExecutor(engine.url, MODEL_NAME)

    def run_in_background(self, executor, attempt, limits):
        pool = ThreadPoolExecutor(max_workers=1)
        self.addCleanup(pool.shutdown)
        return pool.submit(executor, attempt, limits)


class RequestTests(EngineTestCase):
    def test_request_asks_for_exact_prompt_and_output_lengths(self):
        engine, executor = self.start_engine()

        executor(llm_attempt("a", prompt_tokens=20, output_tokens=5), no_limits())

        body = engine.requests[0]
        self.assertEqual(len(body["prompt"]), 20)
        self.assertTrue(all(token in PROMPT_TOKEN_IDS for token in body["prompt"]))
        self.assertEqual((body["max_tokens"], body["min_tokens"]), (5, 5))
        self.assertIs(body["ignore_eos"], True)
        self.assertEqual(body["model"], MODEL_NAME)

    def test_attempts_get_prompts_that_share_no_prefix(self):
        engine, executor = self.start_engine()

        executor(llm_attempt("a"), no_limits())
        executor(llm_attempt("b"), no_limits())

        first, second = (body["prompt"] for body in engine.requests)
        self.assertNotEqual(first[:4], second[:4])

    def test_result_reports_token_count_and_token_times(self):
        _, executor = self.start_engine(ns_per_output_token=1_000_000)

        result = json.loads(executor(llm_attempt("a", output_tokens=5), no_limits()))

        self.assertEqual(result["output_tokens"], 5)
        self.assertGreaterEqual(result["last_token_ns"] - result["first_token_ns"], 4_000_000)

    def test_first_output_is_reported_once(self):
        _, executor = self.start_engine()
        calls = []
        limits = ExecutionLimits(None, Event(), first_output=lambda: calls.append("first"))

        executor(llm_attempt("a", output_tokens=5), limits)

        self.assertEqual(calls, ["first"])

    def test_engine_refusal_is_an_engine_error(self):
        _, executor = self.start_engine(max_model_len=100)

        with self.assertRaisesRegex(EngineError, "HTTP 400.*maximum model length"):
            executor(llm_attempt("a", prompt_tokens=90, output_tokens=20), no_limits())


class StopTests(EngineTestCase):
    def test_cancel_before_first_token_closes_the_connection(self):
        engine, executor = self.start_engine()
        engine.first_token_gate.clear()
        limits = no_limits()
        result = self.run_in_background(executor, llm_attempt("a", output_tokens=1_000), limits)
        self.assertTrue(engine.received.wait(timeout=5))

        limits.cancel_event.set()

        with self.assertRaisesRegex(ExecutionStopped, "RPC ended"):
            result.result(timeout=5)
        engine.first_token_gate.set()
        self.assertTrue(engine.aborted.wait(timeout=5))

    def test_missing_first_token_at_deadline_closes_the_connection(self):
        engine, executor = self.start_engine()
        engine.first_token_gate.clear()
        limits = ExecutionLimits(monotonic_ns() + 50_000_000, Event())

        with self.assertRaisesRegex(ExecutionStopped, "first-token deadline"):
            executor(llm_attempt("a", output_tokens=1_000), limits)

        engine.first_token_gate.set()
        self.assertTrue(engine.aborted.wait(timeout=5))

    def test_tokens_after_the_first_may_arrive_past_the_deadline(self):
        _, executor = self.start_engine(ns_per_output_token=10_000_000)
        limits = ExecutionLimits(monotonic_ns() + 30_000_000, Event())

        result = json.loads(executor(llm_attempt("a", output_tokens=10), limits))

        self.assertEqual(result["output_tokens"], 10)
        self.assertGreater(monotonic_ns(), limits.deadline_ns)


class EngineServerTests(EngineTestCase):
    def test_worker_serves_llm_attempts_through_the_engine(self):
        engine, executor = self.start_engine()
        model = LatencyModel(1_000, 1_000_000, 1_000_000)
        server = WorkerServer("127.0.0.1:0", llm=LlmArtifact(model, executor))
        server.start()
        self.addCleanup(server.stop)
        channel = grpc.insecure_channel(f"127.0.0.1:{server.port}")
        self.addCleanup(channel.close)
        payload = json.dumps({"prompt_tokens": 30, "output_tokens": 7}).encode()
        request = pb.ExecuteRequest(
            worker_id="worker-1", expected_worker_session=1,
            identity=pb.AttemptIdentity(
                request_id="request-a", attempt_id="a", gateway_session="gateway-1",
                artifact_id="llm-v1", input_sha256=hashlib.sha256(payload).digest(),
            ),
            payload=payload, remaining_budget_ns=5_000_000_000,
        )

        admission, outcome = list(rpc.WorkerServiceStub(channel).Execute(request, timeout=5))

        self.assertEqual(admission.admission.disposition, pb.ACCEPTED)
        self.assertEqual(outcome.outcome.code, pb.SUCCESS)
        self.assertEqual(json.loads(outcome.outcome.output)["output_tokens"], 7)
        self.assertEqual(len(engine.requests[0]["prompt"]), 30)


if __name__ == "__main__":
    unittest.main()
