import unittest
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier, Event
from unittest.mock import patch

from src.worker.state import AdmissionRejected, Attempt, WorkerState


def attempt(name):
    return Attempt(name, name, "gateway-1", "v1", name.encode(), 10)


class RetentionTests(unittest.TestCase):
    def test_completed_replay_does_not_extend_retention(self):
        for failed in (False, True):
            with self.subTest(failed=failed), patch("src.worker.state.monotonic_ns", return_value=100) as clock:
                state = WorkerState("w", 1, 0, record_capacity=1, retention_ns=10)
                receipt = state.admit(attempt("a"), 1)
                state.start()
                clock.return_value = 110
                outcome = state.finish("a", **({"error": "failed"} if failed else {"output": b"ok"}))
                clock.return_value = 119
                replay = state.admit_with_status(attempt("a"), 1)
                self.assertTrue(replay.duplicate)
                self.assertEqual((replay.receipt, replay.outcome), (receipt, outcome))
                self.assertEqual(state.finish("a", output=outcome.output, error=outcome.error), outcome)
                with self.assertRaises(AdmissionRejected) as rejected:
                    state.admit(attempt("b"), 1)
                self.assertEqual(rejected.exception.reason, "METADATA_CAPACITY")
                clock.return_value = 120
                state.admit(attempt("b"), 1)
                with self.assertRaises(KeyError):
                    state.outcome("a")

    def test_snapshot_cleans_records_without_changing_capacity(self):
        with patch("src.worker.state.monotonic_ns", return_value=100) as clock:
            state = WorkerState("w", 1, 0, retention_ns=10)
            state.admit(attempt("a"), 1)
            state.start()
            outcome = state.finish("a", output=b"ok")
            clock.return_value = 110
            snapshot = state.snapshot()
            self.assertEqual(snapshot.state_seq, outcome.state_seq + 1)
            self.assertEqual((snapshot.running_count, snapshot.queued_count), (0, 0))
            with self.assertRaises(KeyError):
                state.outcome("a")

    def test_active_records_survive_expiry_and_rpc_cancellation(self):
        with patch("src.worker.state.monotonic_ns", return_value=100) as clock:
            state = WorkerState("w", 1, 4, record_capacity=2, retention_ns=10)
            a = state.admit_with_status(attempt("a"), 1, deadline_ns=120).receipt
            state.start()
            b = state.admit(attempt("b"), 1)
            self.assertFalse(state.cancel("a"))
            clock.return_value = 1000
            snapshot = state.snapshot()
            self.assertEqual((snapshot.running_count, snapshot.queued_count), (1, 1))
            self.assertEqual(state.admit(attempt("a"), 1), a)
            self.assertEqual(state.admit(attempt("b"), 1), b)
            with self.assertRaises(AdmissionRejected) as rejected:
                state.admit(attempt("c"), 1)
            self.assertEqual(rejected.exception.reason, "METADATA_CAPACITY")
            state.finish("a", output=b"ok")
            clock.return_value = 1010
            state.snapshot()
            self.assertEqual(state.start(), attempt("b"))
            self.assertEqual(state.snapshot().running_count, 1)

    def test_cancelled_queue_and_reserved_records_expire(self):
        with patch("src.worker.state.monotonic_ns", return_value=100) as clock:
            state = WorkerState("w", 1, 1, record_capacity=2, retention_ns=10)
            receipts = {name: state.admit(attempt(name), 1) for name in ("a", "b")}
            self.assertTrue(state.cancel("b"))
            self.assertTrue(state.cancel("a"))
            clock.return_value = 109
            self.assertTrue(state.cancel("a"))
            for name, receipt in receipts.items():
                self.assertEqual(state.admit(attempt(name), 1), receipt)
                self.assertIsNone(state.outcome(name))
            clock.return_value = 110
            state.snapshot()
            self.assertFalse(state.cancel("a"))
            state.admit(attempt("c"), 1)
            self.assertEqual(state.start(), attempt("c"))

    def test_deadline_cancellation_at_start_expires(self):
        with patch("src.worker.state.monotonic_ns", return_value=100) as clock:
            state = WorkerState("w", 1, 0, record_capacity=1, retention_ns=10)
            state.admit_with_status(attempt("a"), 1, deadline_ns=105)
            clock.return_value = 105
            self.assertIsNone(state.start())
            self.assertIsNone(state.outcome("a"))
            clock.return_value = 115
            state.admit(attempt("b"), 1)
            self.assertEqual(state.start(), attempt("b"))

    def test_original_deadline_bounds_result_retention(self):
        with patch("src.worker.state.monotonic_ns", return_value=100) as clock:
            state = WorkerState("w", 1, 0, record_capacity=1, retention_ns=10)
            receipt = state.admit_with_status(attempt("a"), 1, deadline_ns=500).receipt
            state.start()
            outcome = state.finish("a", output=b"ok")
            clock.return_value = 499
            replay = state.admit_with_status(attempt("a"), 1, deadline_ns=1000)
            self.assertEqual(replay.receipt, receipt)
            self.assertEqual(state.wait_outcome("a", 0, admission_seq=receipt.admission_seq), outcome)
            clock.return_value = 500
            state.admit(attempt("b"), 1)
            self.assertIsNone(state.wait_outcome("a", 0, admission_seq=receipt.admission_seq))

    def test_late_callback_cannot_touch_a_new_record(self):
        with patch("src.worker.state.monotonic_ns", return_value=100) as clock:
            state = WorkerState("w", 1, 0, retention_ns=10)
            old = state.admit(attempt("a"), 1)
            state.start()
            state.finish("a", output=b"old")
            clock.return_value = 110
            state.snapshot()
            self.assertFalse(state.cancel("a", admission_seq=old.admission_seq))
            # Redelivery after the guarantee expires must not inherit old callbacks.
            new = state.admit(attempt("a"), 1)
            self.assertGreater(new.admission_seq, old.admission_seq)
            self.assertFalse(state.cancel("a", admission_seq=old.admission_seq))
            self.assertIsNone(state.wait_outcome("a", 0, admission_seq=old.admission_seq))
            self.assertEqual(state.start(), attempt("a"))
            state.finish("a", output=b"new")

    def test_waiter_keeps_its_original_result_after_cleanup(self):
        with patch("src.worker.state.monotonic_ns", return_value=100) as clock:
            state = WorkerState("w", 1, 0, retention_ns=10)
            receipt = state.admit(attempt("a"), 1)
            state.start()
            record = state._attempts["a"]
            waiting, release = Event(), Event()

            def wait(timeout):
                waiting.set()
                return release.wait(timeout)

            with patch.object(record.response_ready, "wait", side_effect=wait):
                with ThreadPoolExecutor(max_workers=1) as pool:
                    future = pool.submit(state.wait_outcome, "a", 5, admission_seq=receipt.admission_seq)
                    try:
                        self.assertTrue(waiting.wait(5))
                        original = state.finish("a", output=b"old")
                        clock.return_value = 110
                        state.admit(attempt("a"), 1)
                        state.start()
                        state.finish("a", output=b"new")
                    finally:
                        release.set()
                    self.assertEqual(future.result(5), original)

    def test_cleanup_and_concurrent_admission_share_capacity_check(self):
        with patch("src.worker.state.monotonic_ns", return_value=100) as clock:
            state = WorkerState("w", 1, 4, record_capacity=2, retention_ns=10)
            state.admit(attempt("old"), 1)
            state.start()
            state.finish("old", output=b"ok")
            live = state.admit(attempt("live"), 1)
            state.start()
            clock.return_value = 110
            barrier = Barrier(9)

            def submit(name):
                barrier.wait(5)
                try:
                    return state.admit(attempt(name), 1)
                except AdmissionRejected as error:
                    return error.reason

            with ThreadPoolExecutor(max_workers=9) as pool:
                results = list(pool.map(submit, ["live"] + [f"new-{i}" for i in range(8)]))
            self.assertEqual(results[0], live)
            self.assertEqual(results[1:].count("METADATA_CAPACITY"), 7)
            snapshot = state.snapshot()
            self.assertEqual((snapshot.running_count, snapshot.queued_count), (1, 1))

    def test_retention_must_be_positive(self):
        for retention in (0, -1):
            with self.assertRaises(ValueError):
                WorkerState("w", 1, 0, retention_ns=retention)


if __name__ == "__main__":
    unittest.main()
