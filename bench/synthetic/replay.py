"""Replay a saved workload against one Worker and record client observations."""

import argparse
import asyncio
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
from time import monotonic_ns
import uuid

import grpc

from src.worker.generated import worker_pb2 as pb
from src.worker.generated import worker_pb2_grpc as rpc


def validate_workload(workload):
    if not isinstance(workload, dict):
        raise ValueError("workload must be a JSON object")
    requests = workload.get("requests")
    if not isinstance(requests, list) or not requests:
        raise ValueError("workload must contain requests")
    if type(workload.get("count")) is not int or workload["count"] != len(requests):
        raise ValueError("count must match the request list")
    # A workload with window_ns, such as a recorded trace, may have irregular
    # arrivals. Without it, arrivals follow the fixed interval_ns.
    window_ns = workload.get("window_ns")
    interval = workload.get("interval_ns")
    if window_ns is not None and (type(window_ns) is not int or window_ns <= 0):
        raise ValueError("window_ns must be a positive integer")
    if window_ns is None and (type(interval) is not int or interval <= 0):
        raise ValueError("interval_ns must be a positive integer")
    if workload.get("artifact_id") != "synthetic-v1":
        raise ValueError("expected artifact synthetic-v1")
    seen = set()
    previous_arrival_ns = 0
    for index, request in enumerate(requests):
        if not isinstance(request, dict):
            raise ValueError("requests must be JSON objects")
        request_id = request.get("request_id")
        if not isinstance(request_id, str) or not 0 < len(request_id) <= 128:
            raise ValueError("request_id must contain 1 to 128 characters")
        if request_id in seen:
            raise ValueError("request IDs must be unique")
        seen.add(request_id)
        for field in ("arrival_ns", "deadline_ns", "estimated_work_ns"):
            if type(request.get(field)) is not int:
                raise ValueError(f"{field} must be an integer")
        if window_ns is None and request["arrival_ns"] != index * interval:
            raise ValueError("arrivals must follow the saved fixed interval")
        if window_ns is not None and not (
            previous_arrival_ns <= request["arrival_ns"] < window_ns
        ):
            raise ValueError("arrivals must be nondecreasing and inside window_ns")
        previous_arrival_ns = request["arrival_ns"]
        if not 0 <= request["estimated_work_ns"] <= 5_000_000_000:
            raise ValueError("estimated work exceeds the synthetic Worker limits")
        budget = request["deadline_ns"] - request["arrival_ns"]
        if not 0 < budget <= 60_000_000_000:
            raise ValueError("request budgets must be positive and at most 60 seconds")


async def send_request(stub, request, origin, worker_id, session, run_id):
    result = {
        **request,
        "attempt_id": str(uuid.uuid4()),
        "sent_ns": None,
        "receipt_ns": None,
        "finished_ns": None,
        "admission_status": "not_sent",
        "admission_seq": None,
        "execution_state_seq": None,
        "status": "unknown",
        "reason": None,
        "request_bytes": 0,
        "response_bytes": 0,
    }
    payload = json.dumps({"work_ns": request["estimated_work_ns"]}).encode()
    message = pb.ExecuteRequest(
        worker_id=worker_id, expected_worker_session=session,
        identity=pb.AttemptIdentity(
            request_id=request["request_id"], attempt_id=result["attempt_id"],
            gateway_session=run_id, artifact_id="synthetic-v1",
            input_sha256=hashlib.sha256(payload).digest(),
        ),
        payload=payload,
    )
    now = monotonic_ns() - origin
    remaining = request["deadline_ns"] - now
    if remaining <= 0:
        result.update(status="expired_before_send", finished_ns=now)
        return result
    message.remaining_budget_ns = remaining
    result["sent_ns"] = now
    result["admission_status"] = "unknown"
    result["request_bytes"] = message.ByteSize()
    call = stub.Execute(message, timeout=remaining / 1_000_000_000)
    try:
        async for event in call:
            now = monotonic_ns() - origin
            result["finished_ns"] = now
            result["response_bytes"] += event.ByteSize()
            if (
                event.worker_id != worker_id or event.worker_session != session
                or event.identity != message.identity
            ):
                result.update(status="invalid_response", reason="identity mismatch")
                break
            kind = event.WhichOneof("event")
            if kind == "admission":
                admission = event.admission
                if (
                    result["admission_status"] != "unknown"
                    or admission.disposition != pb.ACCEPTED
                    or not admission.HasField("receipt")
                    or admission.receipt.admission_seq == 0
                    or admission.receipt.estimated_work_ns != request["estimated_work_ns"]
                ):
                    result.update(status="invalid_response", reason="invalid admission")
                    break
                result.update(
                    admission_status="accepted", receipt_ns=now,
                    admission_seq=admission.receipt.admission_seq,
                )
            elif kind == "rejection":
                if (
                    result["admission_status"] == "accepted"
                    or event.rejection.reason not in pb.RejectionReason.values()[1:]
                ):
                    result.update(status="invalid_response", reason="invalid rejection")
                else:
                    result.update(
                        status="rejected", admission_status="rejected",
                        reason=pb.RejectionReason.Name(event.rejection.reason),
                    )
                break
            elif kind == "outcome":
                outcome = event.outcome
                if (
                    result["admission_status"] != "accepted"
                    or outcome.state != pb.EXECUTION_FINISHED
                    or outcome.state_seq <= result["admission_seq"]
                ):
                    result.update(status="invalid_response", reason="invalid completion")
                elif outcome.code == pb.EXECUTION_FAILED:
                    result["execution_state_seq"] = outcome.state_seq
                    result["status"] = "execution_failed"
                elif (
                    outcome.code != pb.SUCCESS or not outcome.HasField("output")
                    or outcome.output != payload
                    or not outcome.HasField("execution_duration_ns")
                    or outcome.execution_duration_ns < 0
                ):
                    result.update(status="invalid_response", reason="invalid result")
                else:
                    result["execution_state_seq"] = outcome.state_seq
                    result["status"] = "success" if now < request["deadline_ns"] else "timeout"
                break
            else:
                result.update(status="invalid_response", reason="missing event")
                break
    except grpc.aio.AioRpcError as error:
        result["finished_ns"] = monotonic_ns() - origin
        result["reason"] = error.code().name
        result["status"] = (
            "timeout" if error.code() == grpc.StatusCode.DEADLINE_EXCEEDED
            else "transport_error"
        )
    finally:
        call.cancel()
    if result["status"] == "unknown":
        result["finished_ns"] = monotonic_ns() - origin
    return result


async def poll_snapshots(stub, origin, worker_id, session, run_id, interval_ns, stop):
    samples = []
    scheduled_ns = 0
    last_seq = 0
    while not stop.is_set():
        request = pb.GetWorkerStateRequest(
            worker_id=worker_id, expected_worker_session=session,
            gateway_session=run_id, poll_id=f"{run_id}:{len(samples)}",
        )
        sample = {
            "poll_id": request.poll_id,
            "scheduled_ns": scheduled_ns,
            "sent_ns": monotonic_ns() - origin,
            "request_bytes": request.ByteSize(),
            "response_bytes": 0,
        }
        try:
            snapshot = await stub.GetWorkerState(request, timeout=1)
            sample["received_ns"] = monotonic_ns() - origin
            sample["response_bytes"] = snapshot.ByteSize()
            if (
                snapshot.worker_id != worker_id or snapshot.worker_session != session
                or snapshot.gateway_session != run_id or snapshot.poll_id != request.poll_id
                or snapshot.state_seq <= last_seq or snapshot.queued_work_ns < 0
                or snapshot.remaining_running_work_ns < 0
            ):
                sample["status"] = "invalid_response"
            else:
                last_seq = snapshot.state_seq
                sample.update(
                    status="success", state_seq=snapshot.state_seq,
                    queued_count=snapshot.queued_count, running_count=snapshot.running_count,
                    queued_work_ns=snapshot.queued_work_ns,
                    remaining_running_work_ns=snapshot.remaining_running_work_ns,
                )
        except grpc.aio.AioRpcError as error:
            sample.update(
                status="transport_error", reason=error.code().name,
                received_ns=monotonic_ns() - origin,
            )
        samples.append(sample)
        # Skip missed ticks instead of sending a burst after a slow poll.
        elapsed = monotonic_ns() - origin
        scheduled_ns = (elapsed // interval_ns + 1) * interval_ns
        try:
            await asyncio.wait_for(stop.wait(), timeout=(scheduled_ns - elapsed) / 1_000_000_000)
        except asyncio.TimeoutError:
            pass
    return samples


def nearest_rank(sorted_values: list[float], fraction: float) -> float | None:
    """Return the nearest-rank percentile of sorted values, or None if empty."""
    if not sorted_values:
        return None
    return sorted_values[math.ceil(fraction * len(sorted_values)) - 1]


def summarize(workload, results, snapshots=()):
    counts = Counter(result["status"] for result in results)
    window_ns = workload.get("window_ns")
    if window_ns is None:
        window_ns = workload["count"] * workload["interval_ns"]
    latencies = sorted(
        (result["finished_ns"] - result["arrival_ns"]) / 1_000_000
        for result in results if result["status"] == "success"
    )
    lags = [
        (result["sent_ns"] - result["arrival_ns"]) / 1_000_000
        for result in results if result["sent_ns"] is not None
    ]
    valid_snapshots = [sample for sample in snapshots if sample["status"] == "success"]
    return {
        "request_count": len(results),
        "measurement_window_ns": window_ns,
        "status_counts": dict(counts),
        "rejection_reasons": dict(Counter(
            r["reason"] for r in results if r["status"] == "rejected"
        )),
        "goodput_per_second": counts["success"] / (window_ns / 1_000_000_000),
        "rejection_rate": counts["rejected"] / len(results),
        "timeout_rate": (counts["timeout"] + counts["expired_before_send"]) / len(results),
        "p95_success_latency_ms": nearest_rank(latencies, 0.95),
        "p99_success_latency_ms": nearest_rank(latencies, 0.99),
        "max_send_lag_ms": max(lags) if lags else None,
        "receipt_count": sum(r["receipt_ns"] is not None for r in results),
        "request_bytes": sum(r["request_bytes"] for r in results),
        "response_bytes": sum(r["response_bytes"] for r in results),
        "snapshot_count": len(valid_snapshots),
        "snapshot_error_count": len(snapshots) - len(valid_snapshots),
        "snapshot_request_bytes": sum(s["request_bytes"] for s in snapshots),
        "snapshot_response_bytes": sum(s["response_bytes"] for s in snapshots),
        "max_sampled_queued_count": max((s["queued_count"] for s in valid_snapshots), default=None),
    }


async def replay(workload, address, worker_id="worker-1", session=1, poll_interval_ms=100):
    validate_workload(workload)
    if not 0 < len(worker_id) <= 128 or not 0 < session < 2**64:
        raise ValueError("invalid worker identity")
    if type(poll_interval_ms) is not int or poll_interval_ms <= 0:
        raise ValueError("poll_interval_ms must be a positive integer")
    run_id = str(uuid.uuid4())
    async with grpc.aio.insecure_channel(address) as channel:
        await asyncio.wait_for(channel.channel_ready(), timeout=5)
        stub = rpc.WorkerServiceStub(channel)
        origin = monotonic_ns()
        tasks = []
        stop_polling = asyncio.Event()
        polling = asyncio.create_task(poll_snapshots(
            stub, origin, worker_id, session, run_id,
            poll_interval_ms * 1_000_000, stop_polling,
        ))
        try:
            for request in workload["requests"]:
                delay = origin + request["arrival_ns"] - monotonic_ns()
                if delay > 0:
                    await asyncio.sleep(delay / 1_000_000_000)
                # Waiting for replies here would change the offered arrival schedule.
                tasks.append(asyncio.create_task(send_request(
                    stub, request, origin, worker_id, session, run_id,
                )))
            results = await asyncio.gather(*tasks)
        finally:
            stop_polling.set()
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            snapshots = await polling
    return {
        "mode": "direct-worker",
        "address": address,
        "worker_id": worker_id,
        "worker_session": session,
        "run_id": run_id,
        "poll_interval_ms": poll_interval_ms,
        "workload": {key: value for key, value in workload.items() if key != "requests"},
        "summary": summarize(workload, results, snapshots),
        "results": results,
        "snapshots": snapshots,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workload", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--address", default="127.0.0.1:50051")
    parser.add_argument("--worker-id", default="worker-1")
    parser.add_argument("--session", type=int, default=1)
    parser.add_argument("--poll-interval-ms", type=int, default=100)
    args = parser.parse_args()
    content = args.workload.read_bytes()
    try:
        report = asyncio.run(replay(
            json.loads(content), args.address, args.worker_id, args.session, args.poll_interval_ms,
        ))
    except (ValueError, asyncio.TimeoutError) as error:
        parser.exit(1, f"Replay failed: {error or 'Worker connection timed out'}\n")
    report["workload_sha256"] = hashlib.sha256(content).hexdigest()
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report["summary"], indent=2))


if __name__ == "__main__":
    main()
