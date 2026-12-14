"""Replay a saved workload against one Worker and record client observations.

A synthetic-v1 request succeeds if its result arrives by its deadline. An
llm-v1 request's deadline is its first-token deadline; its result reports
token times, from which the client derives TTFT (from the scheduled arrival
to the first token) and TPOT (the mean gap between later tokens).
"""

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
from src.worker.llm import LlmResult


SYNTHETIC = "synthetic-v1"
LLM = "llm-v1"
MAX_BUDGET_NS = 60_000_000_000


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
    artifact_id = workload.get("artifact_id")
    if artifact_id not in (SYNTHETIC, LLM):
        raise ValueError(f"expected artifact {SYNTHETIC} or {LLM}")
    if artifact_id == LLM and not all(
        type(workload.get(field)) is int and workload[field] > 0
        for field in ("ttft_slo_ns", "tpot_slo_ns")
    ):
        raise ValueError("an llm-v1 workload needs positive ttft_slo_ns and tpot_slo_ns")
    artifact_fields = ("estimated_work_ns",)
    if artifact_id == LLM:
        artifact_fields = ("finish_deadline_ns", "prompt_tokens", "output_tokens")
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
        for field in ("arrival_ns", "deadline_ns", *artifact_fields):
            if type(request.get(field)) is not int:
                raise ValueError(f"{field} must be an integer")
        if window_ns is None and request["arrival_ns"] != index * interval:
            raise ValueError("arrivals must follow the saved fixed interval")
        if window_ns is not None and not (
            previous_arrival_ns <= request["arrival_ns"] < window_ns
        ):
            raise ValueError("arrivals must be nondecreasing and inside window_ns")
        previous_arrival_ns = request["arrival_ns"]
        if artifact_id == SYNTHETIC and not 0 <= request["estimated_work_ns"] <= 5_000_000_000:
            raise ValueError("estimated work exceeds the synthetic Worker limits")
        if artifact_id == LLM and (
            min(request["prompt_tokens"], request["output_tokens"]) < 1
            or request["finish_deadline_ns"] < request["deadline_ns"]
        ):
            raise ValueError("llm-v1 requests need tokens and a finish deadline after the deadline")
        budget = request["deadline_ns"] - request["arrival_ns"]
        if not 0 < budget <= MAX_BUDGET_NS:
            raise ValueError("request budgets must be positive and at most 60 seconds")


def request_payload(artifact_id, request):
    if artifact_id == LLM:
        fields = {name: request[name] for name in ("prompt_tokens", "output_tokens")}
    else:
        fields = {"work_ns": request["estimated_work_ns"]}
    return json.dumps(fields).encode()


def llm_timing(request, outcome, received_ns):
    """Return the status and token timing of a successful llm-v1 outcome.

    The worker reports token times from the start of execution, so execution
    is taken to start at received_ns - execution_duration_ns. That is later
    than the true start by the time the outcome took to reach the client, so
    TTFT is overstated by that transfer time, which is small on one host.
    """
    try:
        measured = LlmResult.decode(outcome.output)
    except (ValueError, RecursionError):
        return {"status": "invalid_response", "reason": "invalid llm result"}
    return token_timing(request, received_ns - outcome.execution_duration_ns, measured)


def token_timing(request, started_ns, measured):
    """Return the TTFT and TPOT of measured, an LlmResult whose execution began at started_ns.

    started_ns is on the replay clock, which counts from the schedule's origin.
    """
    # With one output token there is no gap between tokens to measure.
    tpot_ns = None
    if measured.output_tokens > 1:
        tpot_ns = (measured.last_token_ns - measured.first_token_ns) / (measured.output_tokens - 1)
    return {
        "status": "success",
        "ttft_ns": started_ns + measured.first_token_ns - request["arrival_ns"],
        "tpot_ns": tpot_ns,
        "output_tokens_received": measured.output_tokens,
    }


async def send_request(
    stub, request, origin, worker_id, session, run_id, artifact_id=SYNTHETIC, on_receipt=None,
):
    """Send one request and return what the client saw of it.

    on_receipt, if given, is called with the admission_seq as soon as the
    worker accepts the request, before the request ends.
    """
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
    if artifact_id == LLM:
        result.update(ttft_ns=None, tpot_ns=None, output_tokens_received=None)
    payload = request_payload(artifact_id, request)
    message = pb.ExecuteRequest(
        worker_id=worker_id, expected_worker_session=session,
        identity=pb.AttemptIdentity(
            request_id=request["request_id"], attempt_id=result["attempt_id"],
            gateway_session=run_id, artifact_id=artifact_id,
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
    # An llm-v1 request may keep streaming after its first-token deadline.
    rpc_deadline_ns = request["deadline_ns"]
    if artifact_id == LLM:
        rpc_deadline_ns = request["finish_deadline_ns"]
    call = stub.Execute(message, timeout=(rpc_deadline_ns - now) / 1_000_000_000)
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
                    or (
                        artifact_id == SYNTHETIC
                        and admission.receipt.estimated_work_ns != request["estimated_work_ns"]
                    )
                ):
                    result.update(status="invalid_response", reason="invalid admission")
                    break
                result.update(
                    admission_status="accepted", receipt_ns=now,
                    admission_seq=admission.receipt.admission_seq,
                )
                if on_receipt is not None:
                    on_receipt(admission.receipt.admission_seq)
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
                    or (artifact_id == SYNTHETIC and outcome.output != payload)
                    or not outcome.HasField("execution_duration_ns")
                    or outcome.execution_duration_ns < 0
                ):
                    result.update(status="invalid_response", reason="invalid result")
                elif artifact_id == LLM:
                    result["execution_state_seq"] = outcome.state_seq
                    result.update(llm_timing(request, outcome, now))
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
    summary = {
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
    if workload["artifact_id"] == LLM:
        summary.update(summarize_llm(workload, results, window_ns))
    return summary


def meets_slos(workload, result):
    """Whether an llm-v1 result succeeded with TTFT and TPOT within the workload's SLOs.

    A request with one output token has no TPOT and meets that SLO.
    """
    return (
        result["status"] == "success"
        and result["ttft_ns"] <= workload["ttft_slo_ns"]
        and (result["tpot_ns"] is None or result["tpot_ns"] <= workload["tpot_slo_ns"])
    )


def summarize_llm(workload, results, window_ns):
    """Return TTFT and TPOT percentiles over successes and goodput against both SLOs.

    A request meets the SLOs if it succeeded with TTFT <= ttft_slo and
    TPOT <= tpot_slo. A request with one output token has no TPOT and meets
    that SLO. Goodput counts those requests per second of the window, token
    goodput their prompt and output tokens per second, and slo_met_share is
    their share of all requests.
    """
    successes = [result for result in results if result["status"] == "success"]
    ttfts_ms = sorted(result["ttft_ns"] / 1_000_000 for result in successes)
    tpots_ms = sorted(
        result["tpot_ns"] / 1_000_000 for result in successes if result["tpot_ns"] is not None
    )
    met = [result for result in successes if meets_slos(workload, result)]
    percentiles = {}
    for percent in (50, 95, 99):
        percentiles[f"p{percent}_ttft_ms"] = nearest_rank(ttfts_ms, percent / 100)
        percentiles[f"p{percent}_tpot_ms"] = nearest_rank(tpots_ms, percent / 100)
    return {
        "slo_met_count": len(met),
        "slo_met_share": len(met) / len(results),
        "slo_goodput_per_second": len(met) / (window_ns / 1_000_000_000),
        "slo_token_goodput_per_second": sum(
            result["prompt_tokens"] + result["output_tokens"] for result in met
        ) / (window_ns / 1_000_000_000),
        **percentiles,
        "output_token_mismatch_count": sum(
            result["output_tokens_received"] != result["output_tokens"] for result in successes
        ),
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
                    stub, request, origin, worker_id, session, run_id, workload["artifact_id"],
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
