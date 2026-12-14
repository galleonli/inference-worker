"""gRPC adapter for the Worker: the synthetic artifact, and llm-v1 when configured."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import signal
from threading import BoundedSemaphore, Event, Thread
from time import monotonic_ns

import grpc

from .engine import VllmExecutor
from .executor import execute_synthetic, run_worker
from .generated import worker_pb2 as pb
from .generated import worker_pb2_grpc as rpc
from .llm import LLM_ARTIFACT_ID, LatencyModel, LlmArtifact, decode_request
from .policy import BoundedFifo, DeadlineAware, TokenBudgetDeadline, WorkCapFifo
from .prediction_log import PredictionLog
from .state import AdmissionRejected, Attempt, WorkerClosed, WorkerState
from .step_model import StepModel


ARTIFACT_ID = "synthetic-v1"
CONFIG_ID = "synthetic-c1"
PROFILE_ID = "synthetic-v1-work-ns"
PROFILE_BUNDLE_ID = "synthetic-v1-profiles"
LLM_PROFILE_ID = "llm-v1-latency-model"
MAX_PAYLOAD_BYTES = 64 * 1024
MAX_WORK_NS = 5_000_000_000
MAX_BUDGET_NS = 60_000_000_000
# Execute streams beyond the admitted attempts, so requests that are rejected
# or duplicates still get an answer while the worker is full. BurstGPT
# timestamps have one-second resolution, so after rate scaling many requests
# arrive at the same instant; each needs its own stream to be told OVERLOADED.
SPARE_EXECUTE_STREAMS = 64


def valid_id(value: str) -> bool:
    return 0 < len(value) <= 128


def decode_work(payload: bytes) -> int:
    if len(payload) > MAX_PAYLOAD_BYTES:
        raise ValueError("payload is too large")
    data = json.loads(payload)
    if not isinstance(data, dict) or not set(data) <= {"work_ns", "text"}:
        raise ValueError("expected work_ns and optional text")
    work = data.get("work_ns")
    if type(work) is not int or not 0 <= work <= MAX_WORK_NS:
        raise ValueError("work_ns must be an integer between 0 and 5000000000")
    if not isinstance(data.get("text", ""), str):
        raise ValueError("text must be a string")
    return work


class WorkerService(rpc.WorkerServiceServicer):
    def __init__(
        self, state: WorkerState, worker_id: str, worker_session: int,
        execute_streams: int, llm: LlmArtifact | None = None,
        *, needs_prompt_tokens: bool = False,
    ):
        self.state = state
        self.worker_id = worker_id
        self.worker_session = worker_session
        self._llm = llm
        # Whether the admission policy needs a prompt length, which only llm-v1 requests have.
        self._needs_prompt_tokens = needs_prompt_tokens
        # The artifacts this worker serves, each with the profile its estimates come from.
        self._profile_ids = {ARTIFACT_ID: PROFILE_ID}
        if llm is not None:
            self._profile_ids[LLM_ARTIFACT_ID] = LLM_PROFILE_ID
        # Keep RPC threads available for snapshots while Execute streams wait.
        self._execute_slots = BoundedSemaphore(execute_streams)

    def _event(self, request, **body):
        return pb.ExecuteEvent(
            worker_id=self.worker_id,
            worker_session=self.worker_session,
            identity=request.identity,
            **body,
        )

    def _outcome(self, request, outcome):
        message = pb.ExecutionOutcome(
            state=pb.EXECUTION_FINISHED,
            state_seq=outcome.state_seq,
            code=pb.SUCCESS if outcome.error is None else pb.EXECUTION_FAILED,
            execution_duration_ns=outcome.execution_duration_ns,
        )
        if outcome.output is not None:
            message.output = outcome.output
        return self._event(request, outcome=message)

    def Execute(self, request, context):
        if not self._execute_slots.acquire(blocking=False):
            context.abort(grpc.StatusCode.RESOURCE_EXHAUSTED, "too many Execute streams")
        try:
            yield from self._execute(request, context)
        finally:
            self._execute_slots.release()

    def _execute(self, request, context):
        received_ns = monotonic_ns()
        identity = request.identity
        reason = None
        if request.worker_id != self.worker_id:
            reason = pb.INVALID_INPUT
        elif request.expected_worker_session != self.worker_session:
            reason = pb.SESSION_MISMATCH
        elif not request.HasField("identity") or not all(valid_id(value) for value in (
            identity.request_id, identity.attempt_id, identity.gateway_session,
            identity.artifact_id,
        )):
            reason = pb.INVALID_INPUT
        elif identity.artifact_id not in self._profile_ids:
            reason = pb.ARTIFACT_UNAVAILABLE
        elif request.remaining_budget_ns <= 0:
            reason = pb.DEADLINE_EXHAUSTED
        elif request.remaining_budget_ns > MAX_BUDGET_NS:
            reason = pb.INVALID_INPUT
        elif (
            len(request.payload) > MAX_PAYLOAD_BYTES
            or len(identity.input_sha256) != 32
            or hashlib.sha256(request.payload).digest() != identity.input_sha256
        ):
            reason = pb.INVALID_INPUT

        work_ns, first_token_ns, prompt_tokens = 0, None, None
        if reason is None:
            try:
                work_ns, first_token_ns, prompt_tokens = self._estimates(
                    identity.artifact_id, request.payload,
                )
            except (ValueError, UnicodeDecodeError, RecursionError):
                reason = pb.INVALID_INPUT
        if reason is not None:
            yield self._event(request, rejection=pb.Rejection(reason=reason))
            return

        deadline_ns = received_ns + request.remaining_budget_ns
        now_ns = monotonic_ns()
        remaining = context.time_remaining()
        rpc_deadline_ns = None
        if remaining is not None:
            rpc_deadline_ns = now_ns + max(0, int(remaining * 1_000_000_000))
            deadline_ns = min(deadline_ns, rpc_deadline_ns)
        # The deadline is when the attempt's first output is due. A synthetic
        # attempt's only output is its result. An llm-v1 attempt streams: the
        # executor stops it if the first token is late, and only the RPC's own
        # timeout bounds how long the rest may take.
        result_deadline_ns = deadline_ns
        if identity.artifact_id == LLM_ARTIFACT_ID:
            result_deadline_ns = rpc_deadline_ns
        ended, owns_attempt = Event(), Event()

        def on_rpc_end():
            ended.set()
            if owns_attempt.is_set():
                self.state.cancel(identity.attempt_id, admission_seq=admission.receipt.admission_seq)

        if not context.add_callback(on_rpc_end):
            ended.set()
        attempt = Attempt(
            identity.request_id, identity.attempt_id, identity.gateway_session,
            identity.artifact_id, request.payload, work_ns, first_token_ns, prompt_tokens,
        )
        try:
            admission = self.state.admit_with_status(
                attempt, request.expected_worker_session,
                deadline_ns=deadline_ns, cancel_event=ended,
            )
        except AdmissionRejected as error:
            yield self._event(request, rejection=pb.Rejection(
                reason=pb.RejectionReason.Value(error.reason),
            ))
            return
        except WorkerClosed:
            context.abort(grpc.StatusCode.UNAVAILABLE, "worker is closing")

        if not admission.duplicate:
            owns_attempt.set()
            # Cancellation may have arrived between admission and this assignment.
            if ended.is_set():
                self.state.cancel(identity.attempt_id, admission_seq=admission.receipt.admission_seq)

        disposition = pb.ACCEPTED
        if admission.duplicate:
            disposition = pb.DUPLICATE_COMPLETED if admission.outcome else pb.DUPLICATE_ACTIVE
        receipt = admission.receipt
        yield self._event(request, admission=pb.Admission(
            disposition=disposition,
            receipt=pb.AdmissionReceipt(
                admission_seq=receipt.admission_seq,
                estimated_work_ns=receipt.estimated_work_ns,
                execution_config_id=CONFIG_ID,
                profile_id=self._profile_ids[identity.artifact_id],
            ),
        ))
        if admission.duplicate:
            if admission.outcome is not None:
                if _passed(result_deadline_ns):
                    context.abort(grpc.StatusCode.DEADLINE_EXCEEDED, "attempt deadline exceeded")
                yield self._outcome(request, admission.outcome)
            return

        timeout = None
        if result_deadline_ns is not None:
            timeout = max(0, (result_deadline_ns - monotonic_ns()) / 1_000_000_000)
        outcome = self.state.wait_outcome(identity.attempt_id, timeout, admission_seq=receipt.admission_seq)
        if ended.is_set() or not context.is_active():
            self.state.cancel(identity.attempt_id, admission_seq=receipt.admission_seq)
            return
        # No outcome means the wait reached the deadline, or the attempt
        # expired before it could start.
        if outcome is None or _passed(result_deadline_ns):
            self.state.cancel(identity.attempt_id, admission_seq=receipt.admission_seq)
            context.abort(grpc.StatusCode.DEADLINE_EXCEEDED, "attempt deadline exceeded")
        yield self._outcome(request, outcome)

    def _estimates(
        self, artifact_id: str, payload: bytes,
    ) -> tuple[int, int | None, int | None]:
        """Return a payload's estimated slot time, time to the first output, and prompt length.

        Only llm-v1 payloads have a prompt; the others get None for both of
        the last two. Raises ValueError if the payload is malformed, or if it
        has no prompt and the admission policy needs one.
        """
        if artifact_id == LLM_ARTIFACT_ID:
            request = decode_request(payload)
            return *self._llm.estimate_ns(request), request.prompt_tokens
        if self._needs_prompt_tokens:
            raise ValueError(f"the admission policy needs a prompt length, which {artifact_id} lacks")
        return decode_work(payload), None, None

    def GetWorkerState(self, request, context):
        if request.worker_id != self.worker_id:
            context.abort(grpc.StatusCode.NOT_FOUND, "unknown worker")
        if request.expected_worker_session != self.worker_session:
            context.abort(grpc.StatusCode.FAILED_PRECONDITION, "worker session mismatch")
        if not valid_id(request.poll_id) or not valid_id(request.gateway_session):
            context.abort(grpc.StatusCode.INVALID_ARGUMENT, "missing or invalid poll identity")
        snapshot = self.state.snapshot()
        return pb.WorkerSnapshot(
            worker_id=snapshot.worker_id,
            worker_session=snapshot.worker_session,
            state_seq=snapshot.state_seq,
            poll_id=request.poll_id,
            gateway_session=request.gateway_session,
            queued_work_ns=snapshot.queued_work_ns,
            remaining_running_work_ns=snapshot.remaining_running_work_ns,
            queued_count=snapshot.queued_count,
            running_count=snapshot.running_count,
            pending_prompt_tokens=snapshot.pending_prompt_tokens,
            decoding_count=snapshot.decoding_count,
            wait_correction=snapshot.wait_correction,
            execution_config_id=CONFIG_ID,
            profile_bundle_id=PROFILE_BUNDLE_ID,
            artifacts=[
                pb.ArtifactStatus(artifact_id=artifact_id, ready=True, profile_id=profile_id)
                for artifact_id, profile_id in self._profile_ids.items()
            ],
        )


def _passed(deadline_ns: int | None) -> bool:
    return deadline_ns is not None and monotonic_ns() >= deadline_ns


class WorkerServer:
    def __init__(
        self, address="127.0.0.1:50051", worker_id="worker-1", worker_session=1,
        queue_capacity=4, record_capacity=1024, execute=execute_synthetic,
        *, retention_ns=60_000_000_000, slots=1, policy=None, llm: LlmArtifact | None = None,
        prediction_log: Path | None = None,
    ):
        """prediction_log, if given, is a CSV file for the policy's predictions; see PredictionLog."""
        if not valid_id(worker_id) or not 0 < worker_session < 2**64:
            raise ValueError("invalid worker identity")
        if policy is None:
            policy = BoundedFifo(queue_capacity)
        self._prediction_log = None if prediction_log is None else PredictionLog(prediction_log)
        self.state = WorkerState(
            worker_id, worker_session, queue_capacity, slots=slots, policy=policy,
            record_capacity=record_capacity, retention_ns=retention_ns,
            prediction_log=self._prediction_log,
        )
        # Every admitted attempt holds its Execute stream until it ends, and the
        # policy admits at most slots + policy.queue_capacity of them, so the
        # streams cannot run out before the policy rejects.
        execute_streams = slots + policy.queue_capacity + SPARE_EXECUTE_STREAMS
        # Eight threads beyond the streams keep snapshots served while every stream waits.
        rpc_threads = execute_streams + 8
        self._pool = ThreadPoolExecutor(max_workers=rpc_threads)
        self._server = grpc.server(
            self._pool, maximum_concurrent_rpcs=rpc_threads,
            options=[("grpc.max_receive_message_length", 128 * 1024)],
        )
        service = WorkerService(
            self.state, worker_id, worker_session, execute_streams, llm,
            needs_prompt_tokens=policy.needs_prompt_tokens,
        )
        rpc.add_WorkerServiceServicer_to_server(service, self._server)
        self.port = self._server.add_insecure_port(address)
        if self.port == 0:
            raise RuntimeError(f"cannot bind {address}")
        self._execute_synthetic = execute
        self._llm = llm
        # One executor thread per slot, each running the same claim-execute loop.
        self._threads = [
            Thread(
                target=run_worker, args=(self.state, self._execute),
                name=f"worker-executor-{index}",
            )
            for index in range(slots)
        ]

    def _execute(self, attempt: Attempt) -> bytes:
        if attempt.artifact_id == LLM_ARTIFACT_ID:
            limits = self.state.execution_limits(attempt.attempt_id)
            return self._llm.execute(attempt, limits)
        return self._execute_synthetic(attempt)

    def start(self):
        for thread in self._threads:
            thread.start()
        self._server.start()

    def stop(self):
        self.state.close()
        self._server.stop(0).wait()
        for thread in self._threads:
            thread.join(timeout=6)
        self._pool.shutdown(wait=True)
        if any(thread.is_alive() for thread in self._threads):
            raise TimeoutError("executor did not stop; release any test barriers")
        # Every record has ended by now, so the log holds them all.
        if self._prediction_log is not None:
            self._prediction_log.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--address", default="127.0.0.1:50051")
    parser.add_argument("--worker-id", default="worker-1")
    parser.add_argument("--session", type=int, default=1)
    parser.add_argument("--queue-capacity", type=int, default=4)
    parser.add_argument("--record-capacity", type=int, default=1024)
    parser.add_argument("--retention-seconds", type=int, default=60)
    parser.add_argument("--slots", type=int, default=1)
    parser.add_argument(
        "--policy", choices=["fifo", "work-cap", "deadline", "token-budget"], default="fifo",
    )
    parser.add_argument("--max-queued-work-ms", type=int, default=1000)
    parser.add_argument("--step-model", type=Path, help="JSON file; required with token-budget")
    parser.add_argument(
        "--tokens-per-step", type=int,
        help="the engine's --max-num-batched-tokens; required with token-budget",
    )
    parser.add_argument(
        "--calibrate", action="store_true",
        help="with token-budget, correct predicted waits by the actual ones",
    )
    parser.add_argument(
        "--prediction-log", type=Path,
        help="with token-budget, a CSV file with one row per accepted request",
    )
    parser.add_argument(
        "--engine-url", help="serve llm-v1 through the vllm serve process at this URL",
    )
    parser.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--latency-model", type=Path, help="JSON file; required with --engine-url")
    parser.add_argument(
        "--assumed-output-tokens", type=int,
        help="estimate slot time with this output length instead of each request's",
    )
    args = parser.parse_args()
    if args.retention_seconds <= 0:
        parser.error("--retention-seconds must be positive")
    if args.slots <= 0:
        parser.error("--slots must be positive")
    if args.max_queued_work_ms < 0:
        parser.error("--max-queued-work-ms must be nonnegative")
    if (args.engine_url is None) != (args.latency_model is None):
        parser.error("--engine-url and --latency-model go together")
    if args.assumed_output_tokens is not None and (
        args.engine_url is None or args.assumed_output_tokens < 1
    ):
        parser.error("--assumed-output-tokens must be positive and needs --engine-url")
    # token-budget counts prompt tokens, which only llm-v1 requests have.
    if (args.policy == "token-budget") != (args.step_model is not None):
        parser.error("--step-model goes with --policy token-budget")
    if (args.policy == "token-budget") != (args.tokens_per_step is not None):
        parser.error("--tokens-per-step goes with --policy token-budget")
    if args.policy == "token-budget" and (args.engine_url is None or args.tokens_per_step < 1):
        parser.error("--policy token-budget needs --engine-url and a positive --tokens-per-step")
    if args.policy != "token-budget" and (args.calibrate or args.prediction_log is not None):
        parser.error("--calibrate and --prediction-log go with --policy token-budget")
    llm = None
    if args.engine_url is not None:
        try:
            latency_model = LatencyModel.load(args.latency_model)
        except (OSError, ValueError) as error:
            parser.error(f"cannot read --latency-model: {error}")
        llm = LlmArtifact(
            latency_model, VllmExecutor(args.engine_url, args.model), args.assumed_output_tokens,
        )
    if args.policy == "work-cap":
        policy = WorkCapFifo(args.queue_capacity, args.max_queued_work_ms * 1_000_000)
    elif args.policy == "deadline":
        policy = DeadlineAware(args.queue_capacity)
    elif args.policy == "token-budget":
        try:
            step_model = StepModel.load(args.step_model)
        except (OSError, ValueError) as error:
            parser.error(f"cannot read --step-model: {error}")
        policy = TokenBudgetDeadline(
            args.queue_capacity, step_model, args.tokens_per_step, calibrate=args.calibrate,
        )
    else:
        policy = BoundedFifo(args.queue_capacity)
    server = WorkerServer(
        args.address, args.worker_id, args.session, args.queue_capacity, args.record_capacity,
        retention_ns=args.retention_seconds * 1_000_000_000, slots=args.slots, policy=policy,
        llm=llm, prediction_log=args.prediction_log,
    )
    stopped = Event()
    signal.signal(signal.SIGINT, lambda *_: stopped.set())
    signal.signal(signal.SIGTERM, lambda *_: stopped.set())
    server.start()
    address = f"{args.address.rsplit(':', 1)[0]}:{server.port}"
    print(f"{args.worker_id} session={args.session} listening on {address}", flush=True)
    try:
        stopped.wait()
    finally:
        server.stop()


if __name__ == "__main__":
    main()
