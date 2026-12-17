"""Pick a replica for each request from polled snapshots and the router's own sends.

The router only decides. A client asks choose() for a replica, then calls
that worker's Execute itself, so token streams never pass through the
router. The client reports back what the worker said: record_receipt() when
the admission receipt arrives, record_result() once the request was rejected
or has ended. The router never rejects or retries; a request the chosen
worker rejects stays rejected.

Each replica has a ReplicaView: its latest snapshot plus the sends the
snapshot does not cover yet. A polling thread calls every replica's
GetWorkerState once per poll interval and gives each new snapshot to its
view, which then drops the sends that, by the accounting rule, the snapshot
already counts. See docs/design.md for the three rules and when each errs.
The local_count strategy reads no snapshot, so with it the router never polls.
"""

from collections.abc import Callable
from dataclasses import dataclass, field
import math
import random
from threading import Event, Lock, Thread
from time import monotonic_ns

import grpc

from src.worker.generated import worker_pb2 as pb
from src.worker.generated import worker_pb2_grpc as rpc
from src.worker.policy import predicted_wait_ns
from src.worker.step_model import StepModel


STRATEGIES = ("round_robin", "p2c", "least_pending", "predicted_wait", "local_count")
ACCOUNTING = ("none", "time", "seq")


@dataclass(frozen=True)
class Replica:
    """One worker the router can send to, and the stub it polls it through.

    The router calls only stub.GetWorkerState(request, timeout=seconds).
    """
    worker_id: str
    worker_session: int
    stub: rpc.WorkerServiceStub


@dataclass
class AccountedSend:
    """A request the router sent that the replica's snapshot may not include yet."""
    request_id: str
    prompt_tokens: int
    # When the router chose the replica, on the monotonic clock.
    sent_ns: int
    # From the admission receipt; None until the receipt arrives.
    admission_seq: int | None = None


@dataclass
class ReplicaView:
    """The router's picture of one replica's load.

    accounting is one of ACCOUNTING:
    - none: the view is the snapshot alone; sends are not recorded.
    - time: a new snapshot drops every send made before its GetWorkerState
      request was sent.
    - seq: a new snapshot drops every send whose admission_seq is known and
      at most the snapshot's state_seq.
    With time and seq, a send is also dropped as soon as its result is known,
    whether the worker rejected it or it ended. The two differ only in which
    sends a new snapshot drops.

    Whatever the accounting, in_flight holds the request ID of every send
    whose result is not known yet; snapshots do not change it.
    """
    accounting: str
    snapshot: pb.WorkerSnapshot
    # Keyed by request ID, in send order.
    sends: dict[str, AccountedSend] = field(default_factory=dict)
    in_flight: set[str] = field(default_factory=set)

    def record_send(self, request_id: str, prompt_tokens: int, sent_ns: int) -> None:
        self.in_flight.add(request_id)
        if self.accounting != "none":
            self.sends[request_id] = AccountedSend(request_id, prompt_tokens, sent_ns)

    def record_receipt(self, request_id: str, admission_seq: int) -> None:
        # A send a snapshot already dropped has nothing left to update.
        send = self.sends.get(request_id)
        if send is not None:
            send.admission_seq = admission_seq

    def record_result(self, request_id: str) -> None:
        self.in_flight.discard(request_id)
        self.sends.pop(request_id, None)

    def apply_snapshot(self, snapshot: pb.WorkerSnapshot, poll_sent_ns: int) -> None:
        """Take a new snapshot whose GetWorkerState request was sent at poll_sent_ns."""
        self.snapshot = snapshot
        if self.accounting == "time":
            self.sends = {
                key: send for key, send in self.sends.items() if send.sent_ns >= poll_sent_ns
            }
        elif self.accounting == "seq":
            self.sends = {
                key: send for key, send in self.sends.items()
                if send.admission_seq is None or send.admission_seq > snapshot.state_seq
            }

    def pending_prompt_tokens(self) -> int:
        """The snapshot's pending prompt tokens plus those of every send still on account."""
        return self.snapshot.pending_prompt_tokens + sum(
            send.prompt_tokens for send in self.sends.values()
        )

    def decoding_count(self) -> int:
        return self.snapshot.decoding_count


class ReplicaPicker:
    """Pick a replica from a list of ReplicaViews by one of STRATEGIES.

    - round_robin: replicas in turn, ignoring load.
    - p2c: two distinct replicas drawn at random; the one with fewer pending
      prompt tokens, the first drawn on a tie.
    - least_pending: the fewest pending prompt tokens.
    - predicted_wait: the smallest predicted_wait_ns() from step_model,
      tokens_per_step, the view's pending prompt tokens and decoding count and
      the request's prompt, times the snapshot's wait_correction. A replica
      whose decoding count leaves no prefill room predicts an infinite wait.
    - local_count: the fewest sends in flight, from the view's in_flight
      alone; the snapshot is not read.
    least_pending, predicted_wait and local_count break ties at random.

    The Router and the multi-replica simulator (bench/sim/routed.py) both
    pick through this class. It keeps only round_robin's position, and the
    caller keeps the views consistent while pick() reads them.
    """

    def __init__(
        self, strategy: str, rng: random.Random,
        *, step_model: StepModel | None = None, tokens_per_step: int | None = None,
    ):
        """step_model and tokens_per_step are needed by predicted_wait only."""
        self.strategy = strategy
        self.step_model = step_model
        self.tokens_per_step = tokens_per_step
        self._rng = rng
        self._next_round_robin = 0

    def pick(self, views: list[ReplicaView], prompt_tokens: int) -> int:
        """Return the index in views of the replica for a request with this prompt."""
        if self.strategy == "round_robin":
            index = self._next_round_robin
            self._next_round_robin = (index + 1) % len(views)
            return index
        if self.strategy == "p2c":
            first, second = self._rng.sample(range(len(views)), 2)
            if views[second].pending_prompt_tokens() < views[first].pending_prompt_tokens():
                return second
            return first
        if self.strategy == "least_pending":
            costs = [view.pending_prompt_tokens() for view in views]
        elif self.strategy == "local_count":
            costs = [len(view.in_flight) for view in views]
        else:
            costs = [self._predicted_wait(view, prompt_tokens) for view in views]
        lowest = min(costs)
        return self._rng.choice([index for index, cost in enumerate(costs) if cost == lowest])

    def _predicted_wait(self, view: ReplicaView, prompt_tokens: int) -> float:
        wait_ns = predicted_wait_ns(
            self.step_model, self.tokens_per_step,
            view.pending_prompt_tokens(), view.decoding_count(), prompt_tokens,
        )
        if wait_ns is None:
            return math.inf
        return wait_ns * view.snapshot.wait_correction


class Router:
    """Choose replicas with one of STRATEGIES over views kept by one of ACCOUNTING.

    The strategies are ReplicaPicker's; rng, step_model and tokens_per_step
    go to it.

    start() polls every replica once, so every view has a snapshot before the
    first choice, then starts the polling thread. The thread waits
    poll_interval_ns, polls the replicas one after another, and repeats, so a
    view's snapshot is at most one interval plus one round of polls old.
    A poll that runs past its 1 s deadline is dropped: the view keeps its
    last snapshot, poll_timeouts counts it for that replica, and polling
    goes on with the next replica. Any other poll error stops polling, and
    stop() raises it. Every view is read and
    changed under one lock, which choose() holds while it decides, so a
    decision never sees half of a snapshot's update. decision_ns keeps how
    long each choose() call took, including the wait for the lock, and
    poll_ns how long each GetWorkerState call took, timed-out ones included.

    With local_count the router never polls: start() gives every view an
    empty snapshot and starts no thread, and poll_interval_ns is not used.
    """

    def __init__(
        self, replicas: list[Replica], strategy: str, accounting: str,
        poll_interval_ns: int, gateway_session: str, rng: random.Random,
        *, step_model: StepModel | None = None, tokens_per_step: int | None = None,
        clock: Callable[[], int] = monotonic_ns,
    ):
        """step_model and tokens_per_step are needed by predicted_wait only."""
        self.replicas = replicas
        self.accounting = accounting
        self.poll_interval_ns = poll_interval_ns
        self.gateway_session = gateway_session
        self.decision_ns: list[int] = []
        # Both written by the polling thread; read them after stop().
        self.poll_ns: list[int] = []
        self.poll_timeouts = [0] * len(replicas)
        self._picker = ReplicaPicker(
            strategy, rng, step_model=step_model, tokens_per_step=tokens_per_step,
        )
        self._clock = clock
        self._views: list[ReplicaView] = []
        self._poll_count = 0
        self._lock = Lock()
        self._stop = Event()
        self._thread: Thread | None = None
        self._poll_error: Exception | None = None

    def start(self) -> None:
        """Take a first snapshot of every replica, then poll in the background."""
        if self._picker.strategy == "local_count":
            self._views = [
                ReplicaView(self.accounting, pb.WorkerSnapshot()) for _ in self.replicas
            ]
            return
        snapshots = [self._poll(replica) for replica in self.replicas]
        self._views = [
            ReplicaView(self.accounting, snapshot) for snapshot, _ in snapshots
        ]
        self._thread = Thread(target=self._poll_loop, name="router-poll", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        """Stop polling. Raises RuntimeError if polling had failed."""
        if self._thread is None:
            return
        self._stop.set()
        self._thread.join()
        if self._poll_error is not None:
            raise RuntimeError("polling a replica failed") from self._poll_error

    def choose(self, request_id: str, prompt_tokens: int) -> int:
        """Return the index of the replica to send to, and put the send on its account."""
        started_ns = self._clock()
        with self._lock:
            index = self._picker.pick(self._views, prompt_tokens)
            self._views[index].record_send(request_id, prompt_tokens, self._clock())
        self.decision_ns.append(self._clock() - started_ns)
        return index

    def record_receipt(self, index: int, request_id: str, admission_seq: int) -> None:
        """Note the admission_seq of a send to replica index that the worker accepted."""
        with self._lock:
            self._views[index].record_receipt(request_id, admission_seq)

    def record_result(self, index: int, request_id: str) -> None:
        """Take a send to replica index off the account once it was rejected or ended."""
        with self._lock:
            self._views[index].record_result(request_id)

    def view(self, index: int) -> ReplicaView:
        """Return replica index's view. For tests; read it only while nothing runs."""
        return self._views[index]

    def apply_snapshot(self, index: int, snapshot: pb.WorkerSnapshot, poll_sent_ns: int) -> None:
        """Give replica index a new snapshot, as the polling thread does."""
        with self._lock:
            self._views[index].apply_snapshot(snapshot, poll_sent_ns)

    def _poll(self, replica: Replica) -> tuple[pb.WorkerSnapshot, int]:
        # Returns the snapshot and when its request was sent.
        request = pb.GetWorkerStateRequest(
            worker_id=replica.worker_id, expected_worker_session=replica.worker_session,
            poll_id=f"{self.gateway_session}:{self._poll_count}",
            gateway_session=self.gateway_session,
        )
        self._poll_count += 1
        sent_ns = self._clock()
        try:
            return replica.stub.GetWorkerState(request, timeout=1), sent_ns
        finally:
            self.poll_ns.append(self._clock() - sent_ns)

    def _poll_loop(self) -> None:
        try:
            while not self._stop.wait(self.poll_interval_ns / 1_000_000_000):
                for index, replica in enumerate(self.replicas):
                    try:
                        snapshot, sent_ns = self._poll(replica)
                    except grpc.RpcError as error:
                        if error.code() != grpc.StatusCode.DEADLINE_EXCEEDED:
                            raise
                        self.poll_timeouts[index] += 1
                        continue
                    self.apply_snapshot(index, snapshot, sent_ns)
        except Exception as error:
            # stop() reports it; until then the views stay at their last snapshot.
            self._poll_error = error
