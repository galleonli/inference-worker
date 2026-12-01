"""How the state reports a predicted record's actual wait to the policy and the prediction log."""

import csv
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic_ns, sleep
import unittest

import grpc

from src.worker.generated import worker_pb2 as pb
from src.worker.generated import worker_pb2_grpc as rpc
from src.worker.llm import LatencyModel, LlmArtifact
from src.worker.policy import Decision, Prediction, TokenBudgetDeadline
from src.worker.prediction_log import PredictionLog, PredictionRow
from src.worker.server import WorkerServer
from src.worker.state import Attempt, WorkerState
from src.worker.step_model import StepModel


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


class ListLog:
    """Keeps added rows in a list instead of a file."""

    def __init__(self):
        self.rows = []

    def add(self, row):
        self.rows.append(row)


def llm_attempt(attempt_id):
    return Attempt(f"request-{attempt_id}", attempt_id, "gateway-1", "llm-v1", b"{}", 10,
                   prompt_tokens=10)


class WaitReportTests(unittest.TestCase):
    def setUp(self):
        self.policy = PredictingPolicy()
        self.log = ListLog()
        self.state = WorkerState(
            "worker-1", 1, 8, slots=2, policy=self.policy, prediction_log=self.log,
        )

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
        self.assertEqual(self.log.rows[0].ending, "expired")

    def test_record_ending_before_its_deadline_without_output_reports_nothing(self):
        self.admit("a", monotonic_ns() + 10_000_000_000)
        self.state.start()

        self.state.finish("a", error="the RPC ended")

        self.assertEqual(self.policy.waits, [])

    def test_each_ended_record_is_logged_once_with_its_prediction(self):
        self.admit("completed", None)
        self.admit("failed", None)
        self.admit("cancelled", None)
        self.state.start()
        self.state.start()
        self.state.execution_limits("completed").first_output()

        self.state.finish("completed", output=b"")
        self.state.finish("failed", error="engine failed")
        self.state.cancel("cancelled")

        rows = {row.attempt_id: row for row in self.log.rows}
        self.assertEqual(len(self.log.rows), 3)
        self.assertEqual(
            {name: row.ending for name, row in rows.items()},
            {"completed": "completed", "failed": "failed", "cancelled": "cancelled"},
        )
        self.assertIsNotNone(rows["completed"].actual_wait_ns)
        self.assertIsNone(rows["failed"].actual_wait_ns)
        self.assertEqual(
            (rows["completed"].predicted_wait_ns, rows["completed"].correction, rows["completed"].budget_ns),
            (PREDICTION.wait_ns, PREDICTION.correction, None),
        )


class PredictionLogTests(unittest.TestCase):
    def test_rows_are_written_with_empty_fields_for_none(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "predictions.csv"
            log = PredictionLog(path)
            log.add(PredictionRow("a", 100, 1.5, 120, 2_000, "completed"))
            log.add(PredictionRow("b", 200, 1.0, None, None, "expired"))

            log.close()

            with path.open(newline="", encoding="utf-8") as file:
                rows = list(csv.reader(file))

        self.assertEqual(rows, [
            ["attempt_id", "predicted_wait_ns", "correction", "actual_wait_ns", "budget_ns", "ending"],
            ["a", "100", "1.5", "120", "2000", "completed"],
            ["b", "200", "1.0", "", "", "expired"],
        ])


def execute_request(attempt_id, artifact_id, payload):
    return pb.ExecuteRequest(
        worker_id="worker-1", expected_worker_session=1,
        identity=pb.AttemptIdentity(
            request_id=f"request-{attempt_id}", attempt_id=attempt_id,
            gateway_session="gateway-1", artifact_id=artifact_id,
            input_sha256=hashlib.sha256(payload).digest(),
        ),
        payload=payload, remaining_budget_ns=5_000_000_000,
    )


class TokenBudgetServerTests(unittest.TestCase):
    def test_server_logs_each_accepted_llm_request(self):
        policy = TokenBudgetDeadline(
            4, StepModel(1_000_000, 0, 0), tokens_per_step=256, calibrate=True,
        )
        llm = LlmArtifact(LatencyModel(1_000, 1_000_000, 1_000_000), execute=lambda *_: b"done")
        with TemporaryDirectory() as directory:
            log_path = Path(directory) / "predictions.csv"
            server = WorkerServer(
                "127.0.0.1:0", slots=4, policy=policy, llm=llm, prediction_log=log_path,
            )
            server.start()
            with grpc.insecure_channel(f"127.0.0.1:{server.port}") as channel:
                stub = rpc.WorkerServiceStub(channel)
                prompt = json.dumps({"prompt_tokens": 10, "output_tokens": 2}).encode()
                llm_messages = list(stub.Execute(
                    execute_request("b", "llm-v1", prompt), timeout=5,
                ))
            server.stop()
            with log_path.open(newline="", encoding="utf-8") as file:
                logged = list(csv.DictReader(file))

        self.assertEqual(llm_messages[-1].outcome.code, pb.SUCCESS)
        self.assertEqual([(row["attempt_id"], row["ending"]) for row in logged], [("b", "completed")])


if __name__ == "__main__":
    unittest.main()
