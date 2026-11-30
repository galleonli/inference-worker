import unittest
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from functools import partial
from threading import Barrier, Event
from unittest.mock import patch

from src.worker.executor import execute_synthetic, run_next, run_worker
from src.worker.state import AdmissionRejected, Attempt, WorkerState


def make_attempt(attempt_id, work_ns=20, artifact_id="v1"):
    return Attempt(
        request_id=f"request-{attempt_id}",
        attempt_id=attempt_id,
        gateway_session="gateway-1",
        artifact_id=artifact_id,
        payload=attempt_id.encode(),
        estimated_work_ns=work_ns,
    )


class WorkerStateTests(unittest.TestCase):
    def test_empty_snapshots_advance_sequence(self):
        state = WorkerState("worker-1", 1, queue_capacity=0)
        first = state.snapshot()
        second = state.snapshot()

        self.assertEqual((first.worker_id, first.worker_session), ("worker-1", 1))
        self.assertEqual(first.state_seq, 1)
        self.assertEqual(second.state_seq, 2)
        self.assertEqual((first.running_count, first.queued_count), (0, 0))
        self.assertEqual(first.queued_work_ns + first.remaining_running_work_ns, 0)

    def test_admission_and_snapshot_share_sequence(self):
        state = WorkerState("worker-1", 1, queue_capacity=1)
        before = state.snapshot()
        first = state.admit(make_attempt("a", 20), 1)
        second = state.admit(make_attempt("b", 30, artifact_id="v2"), 1)
        after = state.snapshot()

        self.assertEqual(first.admission_seq, before.state_seq + 1)
        self.assertEqual(second.admission_seq, first.admission_seq + 1)
        self.assertEqual(after.state_seq, second.admission_seq + 1)
        self.assertEqual((first.worker_id, first.worker_session), ("worker-1", 1))
        self.assertEqual((first.attempt_id, first.estimated_work_ns), ("a", 20))
        self.assertEqual((after.running_count, after.queued_count), (1, 1))
        self.assertEqual(after.remaining_running_work_ns, 20)
        self.assertEqual(after.queued_work_ns, 30)

    def test_zero_queue_accepts_one_and_rejects_next(self):
        state = WorkerState("worker-1", 1, queue_capacity=0)
        first = state.admit(make_attempt("a"), 1)

        with self.assertRaises(AdmissionRejected) as rejected:
            state.admit(make_attempt("b"), 1)

        self.assertEqual(rejected.exception.reason, "OVERLOADED")
        snapshot = state.snapshot()
        self.assertEqual(snapshot.state_seq, first.admission_seq + 1)
        self.assertEqual((snapshot.running_count, snapshot.queued_count), (1, 0))

    def test_duplicate_replays_receipt_even_when_full(self):
        state = WorkerState("worker-1", 1, queue_capacity=1)
        first = state.admit(make_attempt("a"), 1)
        second = state.admit(make_attempt("b", 30), 1)

        self.assertEqual(state.admit(make_attempt("a"), 1), first)
        self.assertEqual(state.admit(make_attempt("b", 30), 1), second)
        snapshot = state.snapshot()
        self.assertEqual(snapshot.state_seq, second.admission_seq + 1)
        self.assertEqual((snapshot.running_count, snapshot.queued_count), (1, 1))
        self.assertEqual(snapshot.queued_work_ns, 30)

    def test_conflicting_attempt_does_not_change_admission(self):
        state = WorkerState("worker-1", 1, queue_capacity=1)
        attempt = make_attempt("a")
        receipt = state.admit(attempt, 1)

        with self.assertRaises(AdmissionRejected) as rejected:
            state.admit(replace(attempt, payload=b"different input"), 1)

        self.assertEqual(rejected.exception.reason, "ATTEMPT_ID_CONFLICT")
        self.assertEqual(state.admit(attempt, 1), receipt)
        snapshot = state.snapshot()
        self.assertEqual(snapshot.state_seq, receipt.admission_seq + 1)
        self.assertEqual(snapshot.queued_count, 0)

    def test_old_session_is_rejected_before_duplicate_lookup(self):
        state = WorkerState("worker-1", 2, queue_capacity=0)
        attempt = make_attempt("a")
        receipt = state.admit(attempt, 2)

        with self.assertRaises(AdmissionRejected) as rejected:
            state.admit(attempt, 1)

        self.assertEqual(rejected.exception.reason, "SESSION_MISMATCH")
        self.assertEqual(state.snapshot().state_seq, receipt.admission_seq + 1)

    def test_invalid_capacity_and_work(self):
        with self.assertRaises(ValueError):
            WorkerState("worker-1", 1, queue_capacity=-1)
        state = WorkerState("worker-1", 1, queue_capacity=0)
        with self.assertRaises(ValueError):
            state.admit(make_attempt("a", -1), 1)
        self.assertEqual(state.snapshot().running_count, 0)
        state.admit(make_attempt("b", 0), 1)
        self.assertEqual(state.snapshot().running_count, 1)

    def test_concurrent_admission_respects_shared_capacity(self):
        state = WorkerState("worker-1", 1, queue_capacity=2)
        barrier = Barrier(12)

        def submit(index):
            barrier.wait(timeout=5)
            try:
                return state.admit(make_attempt(str(index), 10), 1)
            except AdmissionRejected as rejected:
                self.assertEqual(rejected.reason, "OVERLOADED")
                return None

        with ThreadPoolExecutor(max_workers=12) as pool:
            results = list(pool.map(submit, range(12)))

        receipts = [result for result in results if result is not None]
        self.assertEqual(len(receipts), 3)
        self.assertEqual(sorted(r.admission_seq for r in receipts), [1, 2, 3])
        snapshot = state.snapshot()
        self.assertEqual(snapshot.state_seq, 4)
        self.assertEqual((snapshot.running_count, snapshot.queued_count), (1, 2))
        self.assertEqual(snapshot.queued_work_ns, 20)
        self.assertEqual(snapshot.remaining_running_work_ns, 10)

    def test_finish_preserves_fifo_and_replays_completed_attempt(self):
        state = WorkerState("worker-1", 1, queue_capacity=2)
        a, b, c, d = [make_attempt(name) for name in "abcd"]
        receipt = state.admit(a, 1)
        state.admit(b, 1)
        state.admit(c, 1)
        self.assertEqual(state.start(), a)
        self.assertIsNone(state.start())
        outcome = state.finish("a", output=b"result")

        state.admit(d, 1)
        self.assertEqual(state.admit(a, 1), receipt)
        self.assertEqual(state.outcome("a"), outcome)
        self.assertEqual(state.start(), b)
        # A duplicate completion cannot release B's slot.
        self.assertEqual(state.finish("a", output=b"result"), outcome)
        self.assertIsNone(state.start())
        state.finish("b", output=b"")
        self.assertEqual(state.start(), c)
        state.finish("c", output=b"")
        self.assertEqual(state.start(), d)
        state.finish("d", output=b"")
        snapshot = state.snapshot()
        self.assertEqual((snapshot.running_count, snapshot.queued_count), (0, 0))

    def test_finish_requires_start_and_consistent_result(self):
        state = WorkerState("worker-1", 1, queue_capacity=0)
        state.admit(make_attempt("a"), 1)
        with self.assertRaises(ValueError):
            state.finish("a", output=b"too early")
        self.assertIsNotNone(state.start())
        with self.assertRaises(ValueError):
            state.finish("a")
        outcome = state.finish("a", output=b"result")
        with self.assertRaises(ValueError):
            state.finish("a", output=b"different result")
        self.assertEqual(state.outcome("a"), outcome)

    def test_running_estimate_can_reach_zero_without_releasing_slot(self):
        state = WorkerState("worker-1", 1, queue_capacity=0)
        state.admit(make_attempt("a", 20), 1)
        with patch("src.worker.state.monotonic_ns", side_effect=[100, 105, 125, 130]):
            state.start()
            first = state.snapshot()
            second = state.snapshot()
            outcome = state.finish("a", output=b"done")

        self.assertEqual(first.remaining_running_work_ns, 15)
        self.assertEqual(second.remaining_running_work_ns, 0)
        self.assertEqual(second.running_count, 1)
        self.assertGreater(second.state_seq, first.state_seq)
        self.assertEqual(outcome.state_seq, second.state_seq + 1)
        self.assertEqual(outcome.execution_duration_ns, 30)

    def test_cancel_waiting_and_reserved_tasks(self):
        state = WorkerState("worker-1", 1, queue_capacity=2)
        a, b, c = [make_attempt(name) for name in "abc"]
        receipt = state.admit(a, 1)
        state.admit(b, 1)
        state.admit(c, 1)

        self.assertTrue(state.cancel("b"))
        self.assertTrue(state.cancel("b"))
        self.assertTrue(state.cancel("a"))
        self.assertEqual(state.admit(a, 1), receipt)
        self.assertIsNone(state.outcome("a"))
        self.assertEqual(state.start(), c)
        self.assertFalse(state.cancel("c"))
        state.finish("c", output=b"done")
        self.assertIsNone(state.start())

    def test_cancel_races_with_start(self):
        state = WorkerState("worker-1", 1, queue_capacity=0)
        attempt = make_attempt("a")
        state.admit(attempt, 1)
        barrier = Barrier(2)

        def start():
            barrier.wait(timeout=5)
            return state.start()

        def cancel():
            barrier.wait(timeout=5)
            return state.cancel("a")

        with ThreadPoolExecutor(max_workers=2) as pool:
            starting = pool.submit(start)
            cancelling = pool.submit(cancel)
            claimed = starting.result(timeout=5)
            removed = cancelling.result(timeout=5)

        if removed:
            self.assertIsNone(claimed)
            self.assertEqual(state.snapshot().running_count, 0)
        else:
            self.assertEqual(claimed, attempt)
            self.assertEqual(state.snapshot().running_count, 1)
            state.finish("a", output=b"done")

    def test_retained_records_have_a_capacity_limit(self):
        state = WorkerState("worker-1", 1, queue_capacity=0, record_capacity=1)
        attempt = make_attempt("a")
        receipt = state.admit(attempt, 1)
        state.start()
        state.finish("a", output=b"done")

        self.assertEqual(state.admit(attempt, 1), receipt)
        with self.assertRaises(AdmissionRejected) as rejected:
            state.admit(make_attempt("b"), 1)
        self.assertEqual(rejected.exception.reason, "METADATA_CAPACITY")
        self.assertEqual(state.snapshot().running_count, 0)


class DeadlineTests(unittest.TestCase):
    def test_expired_or_cancelled_request_is_not_admitted(self):
        state = WorkerState("worker-1", 1, queue_capacity=0)
        with patch("src.worker.state.monotonic_ns", return_value=100):
            with self.assertRaises(AdmissionRejected) as rejected:
                state.admit_with_status(make_attempt("a"), 1, deadline_ns=100)
            self.assertEqual(rejected.exception.reason, "DEADLINE_EXHAUSTED")
        cancelled = Event()
        cancelled.set()
        with self.assertRaises(AdmissionRejected):
            state.admit_with_status(make_attempt("b"), 1, cancel_event=cancelled)
        self.assertEqual(state.snapshot().running_count, 0)

    def test_duplicate_does_not_extend_deadline(self):
        state = WorkerState("worker-1", 1, queue_capacity=0)
        attempt = make_attempt("a")
        with patch("src.worker.state.monotonic_ns", return_value=100):
            first = state.admit_with_status(attempt, 1, deadline_ns=110)
            duplicate = state.admit_with_status(attempt, 1, deadline_ns=1000)
        self.assertFalse(first.duplicate)
        self.assertTrue(duplicate.duplicate)
        self.assertEqual(first.receipt, duplicate.receipt)
        with patch("src.worker.state.monotonic_ns", return_value=120):
            self.assertIsNone(state.start())
        self.assertIsNone(state.wait_outcome("a", timeout=0))
        self.assertEqual(state.snapshot().running_count, 0)

    def test_cancellation_is_checked_again_before_start(self):
        state = WorkerState("worker-1", 1, queue_capacity=1)
        cancelled = Event()
        state.admit_with_status(make_attempt("a"), 1, cancel_event=cancelled)
        state.admit(make_attempt("b"), 1)
        cancelled.set()
        self.assertEqual(state.start().attempt_id, "b")
        self.assertIsNone(state.outcome("a"))


class WaitingTests(unittest.TestCase):
    def test_close_wakes_idle_waiter(self):
        state = WorkerState("worker-1", 1, queue_capacity=0)
        self.assert_wakes(state, state.close, None)
        state.close()
        self.assertIsNone(state.start(block=True))

    def test_close_allows_existing_tasks_to_drain(self):
        state = WorkerState("worker-1", 1, queue_capacity=1)
        a, b = make_attempt("a"), make_attempt("b")
        state.admit(a, 1)
        state.admit(b, 1)
        self.assertEqual(state.start(), a)
        state.close()
        self.assertEqual(state.snapshot().running_count, 1)
        state.finish("a", output=b"a")
        self.assertEqual(state.start(block=True), b)
        state.finish("b", output=b"b")
        self.assertIsNone(state.start(block=True))

    def test_close_rejects_new_attempts_but_replays_receipts(self):
        state = WorkerState("worker-1", 1, queue_capacity=0, record_capacity=1)
        attempt = make_attempt("a")
        receipt = state.admit(attempt, 1)
        state.close()
        self.assertEqual(state.admit(attempt, 1), receipt)
        with self.assertRaisesRegex(RuntimeError, "worker is closed"):
            state.admit(make_attempt("b"), 1)

    def assert_wakes(self, state, change, expected):
        waiting = Event()
        original_wait = state._ready.wait

        def wait():
            waiting.set()
            return original_wait()

        with patch.object(state._ready, "wait", side_effect=wait):
            with ThreadPoolExecutor(max_workers=1) as pool:
                future = pool.submit(state.start, block=True)
                reached_wait = waiting.wait(timeout=5)
                change()
                try:
                    self.assertTrue(reached_wait)
                    self.assertEqual(future.result(timeout=5), expected)
                finally:
                    # Let the thread exit even if the notification was missing.
                    with state._ready:
                        state._ready.notify_all()

    def test_admission_wakes_idle_waiter(self):
        state = WorkerState("worker-1", 1, queue_capacity=0)
        attempt = make_attempt("a")
        self.assert_wakes(state, lambda: state.admit(attempt, 1), attempt)

    def test_finish_wakes_waiter_for_queue_head(self):
        state = WorkerState("worker-1", 1, queue_capacity=1)
        a, b = make_attempt("a"), make_attempt("b")
        state.admit(a, 1)
        state.start()
        state.admit(b, 1)
        self.assert_wakes(state, lambda: state.finish("a", output=b"done"), b)


class WorkerLoopTests(unittest.TestCase):
    def test_idle_worker_wakes_for_task_and_waits_again(self):
        state = WorkerState("worker-1", 1, queue_capacity=0)
        waiting = Event()
        original_wait = state._ready.wait

        def wait():
            waiting.set()
            return original_wait()

        with patch.object(state._ready, "wait", side_effect=wait):
            with ThreadPoolExecutor(max_workers=1) as pool:
                future = pool.submit(run_worker, state, execute_synthetic)
                try:
                    self.assertTrue(waiting.wait(timeout=5))
                    waiting.clear()
                    state.admit(make_attempt("a"), 1)
                    self.assertTrue(waiting.wait(timeout=5))
                    self.assertEqual(state.outcome("a").output, b"a")
                    self.assertFalse(future.done())
                finally:
                    state.close()
                future.result(timeout=5)

    def test_close_waits_for_running_task_and_drains_fifo(self):
        state = WorkerState("worker-1", 1, queue_capacity=2)
        started, release = Event(), Event()
        executed = []

        def execute(attempt):
            executed.append(attempt.attempt_id)
            return execute_synthetic(attempt, started=started, release=release)

        state.admit(make_attempt("a"), 1)
        with ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(run_worker, state, execute)
            try:
                self.assertTrue(started.wait(timeout=5))
                state.admit(make_attempt("b"), 1)
                state.admit(make_attempt("c"), 1)
                state.close()
                self.assertFalse(future.done())
                self.assertIsNone(state.outcome("a"))
                self.assertEqual(state.snapshot().running_count, 1)
            finally:
                state.close()
                release.set()
            future.result(timeout=5)

        self.assertEqual(executed, ["a", "b", "c"])
        for name in "abc":
            self.assertEqual(state.outcome(name).output, name.encode())
        snapshot = state.snapshot()
        self.assertEqual((snapshot.running_count, snapshot.queued_count), (0, 0))

    def test_failed_task_does_not_stop_loop(self):
        state = WorkerState("worker-1", 1, queue_capacity=1)
        state.admit(make_attempt("a"), 1)
        state.admit(make_attempt("b"), 1)
        state.close()

        def execute(attempt):
            if attempt.attempt_id == "a":
                raise RuntimeError("synthetic failure")
            return execute_synthetic(attempt)

        with ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(run_worker, state, execute)
            future.result(timeout=5)

        self.assertEqual(state.outcome("a").error, "RuntimeError: synthetic failure")
        self.assertEqual(state.outcome("b").output, b"b")


class ExecutorTests(unittest.TestCase):
    def test_running_cancellation_keeps_slot_until_executor_returns(self):
        state = WorkerState("worker-1", 1, queue_capacity=0)
        started, release, finished = Event(), Event(), Event()
        execute = partial(
            execute_synthetic, started=started, release=release, finished=finished,
        )
        state.admit(make_attempt("a"), 1)

        with ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(run_next, state, execute)
            try:
                self.assertTrue(started.wait(timeout=5))
                self.assertFalse(state.cancel("a"))
                self.assertFalse(finished.is_set())
                with self.assertRaises(AdmissionRejected) as rejected:
                    state.admit(make_attempt("b"), 1)
                self.assertEqual(rejected.exception.reason, "OVERLOADED")
                self.assertIsNone(run_next(state, execute_synthetic))
            finally:
                release.set()
            outcome = future.result(timeout=5)

        self.assertTrue(finished.is_set())
        self.assertEqual(outcome.output, b"a")
        self.assertIsNone(outcome.error)
        state.admit(make_attempt("c"), 1)
        self.assertEqual(run_next(state, execute_synthetic).output, b"c")

    def test_cancelled_queue_entry_never_reaches_executor(self):
        state = WorkerState("worker-1", 1, queue_capacity=2)
        for name in "abc":
            state.admit(make_attempt(name), 1)
        state.cancel("b")
        executed = []

        def execute(attempt):
            executed.append(attempt.attempt_id)
            return execute_synthetic(attempt)

        run_next(state, execute)
        run_next(state, execute)
        self.assertIsNone(run_next(state, execute))
        self.assertEqual(executed, ["a", "c"])

    def test_executor_failure_releases_slot_and_is_recorded(self):
        state = WorkerState("worker-1", 1, queue_capacity=1)
        state.admit(make_attempt("a"), 1)
        state.admit(make_attempt("b"), 1)

        def fail(attempt):
            raise RuntimeError("synthetic failure")

        outcome = run_next(state, fail)
        self.assertEqual(outcome.error, "RuntimeError: synthetic failure")
        self.assertIsNone(outcome.output)
        self.assertEqual(state.outcome("a"), outcome)
        self.assertEqual(run_next(state, execute_synthetic).output, b"b")


if __name__ == "__main__":
    unittest.main()
