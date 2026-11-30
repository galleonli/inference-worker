import hashlib
import json
from threading import Barrier, Event
import unittest
from unittest.mock import patch

import grpc

from src.worker.executor import execute_synthetic
from src.worker.generated import worker_pb2 as pb
from src.worker.generated import worker_pb2_grpc as rpc
from src.worker.server import WorkerServer


def request(attempt_id):
    payload = json.dumps({"work_ns": 0}).encode()
    return pb.ExecuteRequest(
        worker_id="worker-1", expected_worker_session=1,
        identity=pb.AttemptIdentity(
            request_id=f"request-{attempt_id}", attempt_id=attempt_id,
            gateway_session="gateway-1", artifact_id="synthetic-v1",
            input_sha256=hashlib.sha256(payload).digest(),
        ),
        payload=payload, remaining_budget_ns=5_000_000_000,
    )


class BurstTests(unittest.TestCase):
    def test_simultaneous_arrivals_at_a_full_worker_are_all_overloaded(self):
        release = Event()
        server = WorkerServer(
            "127.0.0.1:0", queue_capacity=0,
            execute=lambda attempt: execute_synthetic(attempt, release=release),
        )
        server.start()
        self.addCleanup(server.stop)
        self.addCleanup(release.set)
        channel = grpc.insecure_channel(f"127.0.0.1:{server.port}")
        self.addCleanup(channel.close)
        stub = rpc.WorkerServiceStub(channel)
        running = stub.Execute(request("running"), timeout=5)
        self.assertEqual(next(running).admission.disposition, pb.ACCEPTED)
        # Hold every burst request inside admission until all of them hold a
        # stream at once; a stream limit that is too small breaks the barrier.
        everyone_arrived = Barrier(64, timeout=5)
        admit = server.state.admit_with_status

        def admit_after_barrier(*args, **kwargs):
            everyone_arrived.wait()
            return admit(*args, **kwargs)

        with patch.object(server.state, "admit_with_status", side_effect=admit_after_barrier):
            streams = [
                stub.Execute(request(f"burst-{index}"), timeout=5)
                for index in range(64)
            ]
            first_messages = [next(stream) for stream in streams]

        reasons = [message.rejection.reason for message in first_messages]
        self.assertEqual(reasons, [pb.OVERLOADED] * 64)


if __name__ == "__main__":
    unittest.main()
