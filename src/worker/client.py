"""Submit one synthetic task and query the Worker snapshot."""

import argparse
import hashlib
import json
import uuid

import grpc
from google.protobuf.json_format import MessageToDict

from .generated import worker_pb2 as pb
from .generated import worker_pb2_grpc as rpc


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--address", default="127.0.0.1:50051")
    parser.add_argument("--worker-id", default="worker-1")
    parser.add_argument("--session", type=int, default=1)
    parser.add_argument("--work-ms", type=int, default=10)
    parser.add_argument("--text", default="hello")
    args = parser.parse_args()
    payload = json.dumps({"work_ns": args.work_ms * 1_000_000, "text": args.text}).encode()
    gateway_session = str(uuid.uuid4())
    request = pb.ExecuteRequest(
        worker_id=args.worker_id,
        expected_worker_session=args.session,
        identity=pb.AttemptIdentity(
            request_id=str(uuid.uuid4()), attempt_id=str(uuid.uuid4()),
            gateway_session=gateway_session, artifact_id="synthetic-v1",
            input_sha256=hashlib.sha256(payload).digest(),
        ),
        payload=payload,
        remaining_budget_ns=10_000_000_000,
    )
    succeeded = False
    try:
        with grpc.insecure_channel(args.address) as channel:
            stub = rpc.WorkerServiceStub(channel)
            for event in stub.Execute(request, timeout=10):
                print(json.dumps(MessageToDict(event, preserving_proto_field_name=True)))
                if event.HasField("outcome") and event.outcome.code == pb.SUCCESS:
                    succeeded = event.outcome.output == payload
            snapshot = stub.GetWorkerState(pb.GetWorkerStateRequest(
                worker_id=args.worker_id, expected_worker_session=args.session,
                gateway_session=gateway_session, poll_id=str(uuid.uuid4()),
            ), timeout=5)
            print(json.dumps(MessageToDict(snapshot, preserving_proto_field_name=True)))
    except grpc.RpcError as error:
        parser.exit(1, f"{error.code().name}: {error.details()}\n")
    if not succeeded:
        parser.exit(1, "request did not produce the expected output\n")


if __name__ == "__main__":
    main()
