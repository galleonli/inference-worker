"""Replica views under each accounting rule, and each routing strategy."""

import random
from threading import Event
import unittest

import grpc

from src.router.router import Replica, ReplicaPicker, ReplicaView, Router
from src.worker.generated import worker_pb2 as pb
from src.worker.policy import predicted_wait_ns
from src.worker.step_model import StepModel


STEP_MODEL = StepModel(10_000_000, 100_000, 50_000)


def snapshot(state_seq=1, pending=0, decoding=0, correction=1.0):
    return pb.WorkerSnapshot(
        state_seq=state_seq, pending_prompt_tokens=pending, decoding_count=decoding,
        wait_correction=correction,
    )


class FakeStub:
    """Answers GetWorkerState with the snapshots it is given, the last one repeatedly."""

    def __init__(self, *snapshots):
        self.snapshots = list(snapshots)
        self.requests = []
        self.polled = Event()

    def GetWorkerState(self, request, timeout):
        self.requests.append(request)
        self.polled.set()
        if len(self.snapshots) > 1:
            return self.snapshots.pop(0)
        return self.snapshots[0]


class RpcFailure(grpc.RpcError):
    """A gRPC error with a status code, as a stub raises it."""

    def __init__(self, status):
        super().__init__(status)
        self.status = status

    def code(self):
        return self.status


class Clock:
    """A clock that moves only when the test sets it."""

    def __init__(self):
        self.now_ns = 0

    def __call__(self):
        return self.now_ns


def make_router(strategy, *snapshots, accounting="seq", seed=0, clock=None, **wait_model):
    replicas = [
        Replica(f"worker-{index}", 1, FakeStub(state)) for index, state in enumerate(snapshots)
    ]
    router = Router(
        replicas, strategy, accounting, poll_interval_ns=3600 * 1_000_000_000,
        gateway_session="router-1", rng=random.Random(seed), clock=clock or Clock(),
        **wait_model,
    )
    router.start()
    return router


class ViewAccountingTests(unittest.TestCase):
    def test_none_records_nothing(self):
        view = ReplicaView("none", snapshot(pending=50))

        view.record_send("a", 100, sent_ns=10)

        self.assertEqual(view.pending_prompt_tokens(), 50)

    def test_sends_add_to_the_snapshot_until_dropped(self):
        view = ReplicaView("seq", snapshot(pending=50, decoding=3))

        view.record_send("a", 100, sent_ns=10)
        view.record_send("b", 20, sent_ns=11)

        self.assertEqual(view.pending_prompt_tokens(), 170)
        self.assertEqual(view.decoding_count(), 3)

    def test_time_drops_sends_made_before_the_poll_was_sent(self):
        view = ReplicaView("time", snapshot())
        view.record_send("before", 100, sent_ns=10)
        view.record_send("same", 20, sent_ns=20)
        view.record_send("after", 5, sent_ns=30)

        view.apply_snapshot(snapshot(state_seq=9, pending=100), poll_sent_ns=20)

        self.assertEqual(list(view.sends), ["same", "after"])
        self.assertEqual(view.pending_prompt_tokens(), 125)

    def test_seq_drops_sends_whose_admission_the_snapshot_covers(self):
        view = ReplicaView("seq", snapshot())
        for request_id in ("covered", "equal", "later", "no-receipt"):
            view.record_send(request_id, 10, sent_ns=0)
        view.record_receipt("covered", 4)
        view.record_receipt("equal", 5)
        view.record_receipt("later", 6)

        view.apply_snapshot(snapshot(state_seq=5), poll_sent_ns=100)

        self.assertEqual(list(view.sends), ["later", "no-receipt"])

    def test_seq_ignores_send_times(self):
        view = ReplicaView("seq", snapshot())
        view.record_send("a", 10, sent_ns=0)

        view.apply_snapshot(snapshot(state_seq=5), poll_sent_ns=100)

        self.assertEqual(list(view.sends), ["a"])

    def test_time_ignores_receipts(self):
        view = ReplicaView("time", snapshot())
        view.record_send("a", 10, sent_ns=100)
        view.record_receipt("a", 1)

        view.apply_snapshot(snapshot(state_seq=5), poll_sent_ns=50)

        self.assertEqual(list(view.sends), ["a"])

    def test_results_drop_sends_under_both_rules(self):
        for accounting in ("time", "seq"):
            view = ReplicaView(accounting, snapshot())
            view.record_send("rejected", 10, sent_ns=0)
            view.record_send("ended", 20, sent_ns=0)
            view.record_send("running", 30, sent_ns=0)

            view.record_result("rejected")
            view.record_result("ended")

            self.assertEqual(list(view.sends), ["running"], accounting)

    def test_a_receipt_or_result_for_a_dropped_send_changes_nothing(self):
        view = ReplicaView("seq", snapshot())
        view.record_send("a", 10, sent_ns=0)
        view.record_result("a")

        view.record_receipt("a", 3)
        view.record_result("a")

        self.assertEqual(view.sends, {})

    def test_none_takes_the_snapshot_alone(self):
        view = ReplicaView("none", snapshot(pending=5))

        view.apply_snapshot(snapshot(state_seq=2, pending=40, decoding=2), poll_sent_ns=0)

        self.assertEqual((view.pending_prompt_tokens(), view.decoding_count()), (40, 2))


class StrategyTests(unittest.TestCase):
    def test_round_robin_takes_replicas_in_turn(self):
        router = make_router("round_robin", snapshot(), snapshot(pending=0), snapshot())
        self.addCleanup(router.stop)

        chosen = [router.choose(f"r{index}", 10) for index in range(7)]

        self.assertEqual(chosen, [0, 1, 2, 0, 1, 2, 0])

    def test_least_pending_counts_the_router_s_own_sends(self):
        router = make_router("least_pending", snapshot(pending=100), snapshot(pending=150))
        self.addCleanup(router.stop)

        first = router.choose("a", 80)
        # Replica 0 now has 180 pending in the view, so replica 1 is lighter.
        second = router.choose("b", 10)

        self.assertEqual((first, second), (0, 1))

    def test_least_pending_breaks_ties_at_random(self):
        router = make_router("least_pending", snapshot(), snapshot(), accounting="none")
        self.addCleanup(router.stop)

        chosen = {router.choose(f"r{index}", 10) for index in range(50)}

        self.assertEqual(chosen, {0, 1})

    def test_p2c_picks_the_lighter_of_the_two_drawn(self):
        router = make_router(
            "p2c", snapshot(pending=0), snapshot(pending=500), snapshot(pending=900),
            accounting="none",
        )
        self.addCleanup(router.stop)

        chosen = [router.choose(f"r{index}", 10) for index in range(60)]

        # The heaviest replica wins no draw, and the lightest wins every draw it is in.
        self.assertNotIn(2, chosen)
        self.assertEqual(set(chosen), {0, 1})

    def test_predicted_wait_uses_the_policy_formula_and_correction(self):
        wait_model = {"step_model": STEP_MODEL, "tokens_per_step": 256}
        # Same load, but replica 0's worker has seen first tokens come 3x late.
        router = make_router(
            "predicted_wait",
            snapshot(pending=200, decoding=10, correction=3.0),
            snapshot(pending=600, decoding=10, correction=1.0),
            accounting="none", **wait_model,
        )
        self.addCleanup(router.stop)
        uncorrected = [
            predicted_wait_ns(STEP_MODEL, 256, pending, 10, 50) for pending in (200, 600)
        ]

        chosen = router.choose("a", 50)

        self.assertLess(uncorrected[0], uncorrected[1])
        self.assertLess(uncorrected[1], 3 * uncorrected[0])
        self.assertEqual(chosen, 1)

    def test_predicted_wait_avoids_a_replica_with_no_prefill_room(self):
        router = make_router(
            "predicted_wait", snapshot(decoding=256), snapshot(pending=5000, decoding=10),
            accounting="none", step_model=STEP_MODEL, tokens_per_step=256,
        )
        self.addCleanup(router.stop)

        self.assertEqual(router.choose("a", 10), 1)

    def test_local_count_takes_the_fewest_sends_in_flight(self):
        # The snapshots say replica 1 is far busier; local_count never reads them.
        router = make_router(
            "local_count", snapshot(pending=0), snapshot(pending=10_000), accounting="none",
        )
        self.addCleanup(router.stop)

        first = router.choose("a", 10)
        second = router.choose("b", 10)
        router.record_result(first, "a")
        third = router.choose("c", 10)

        self.assertNotEqual(first, second)
        self.assertEqual(third, first)

    def test_local_count_breaks_ties_at_random(self):
        router = make_router("local_count", snapshot(), snapshot(), accounting="none")
        self.addCleanup(router.stop)
        chosen = set()
        for index in range(50):
            replica = router.choose(f"r{index}", 10)
            chosen.add(replica)
            router.record_result(replica, f"r{index}")

        self.assertEqual(chosen, {0, 1})

    def test_every_decision_is_timed(self):
        router = make_router("round_robin", snapshot(), snapshot())
        self.addCleanup(router.stop)

        for index in range(5):
            router.choose(f"r{index}", 10)

        self.assertEqual(len(router.decision_ns), 5)
        self.assertTrue(all(duration >= 0 for duration in router.decision_ns))


class PickerTests(unittest.TestCase):
    def test_the_picker_works_on_views_without_a_router(self):
        # The multi-replica simulator picks this way, with views it keeps itself.
        views = [ReplicaView("seq", snapshot(pending=300)), ReplicaView("seq", snapshot())]
        picker = ReplicaPicker("least_pending", random.Random(0))

        first = picker.pick(views, 10)
        views[first].record_send("a", 400, sent_ns=0)
        second = picker.pick(views, 10)

        self.assertEqual((first, second), (1, 0))

    def test_in_flight_ignores_snapshots_and_accounting(self):
        for accounting in ("none", "time", "seq"):
            with self.subTest(accounting=accounting):
                view = ReplicaView(accounting, snapshot(state_seq=1))
                view.record_send("a", 10, sent_ns=0)
                view.record_send("b", 10, sent_ns=0)
                view.record_receipt("a", 2)
                view.apply_snapshot(snapshot(state_seq=5, pending=20), poll_sent_ns=100)

                self.assertEqual(view.in_flight, {"a", "b"})
                view.record_result("b")
                self.assertEqual(view.in_flight, {"a"})

    def test_round_robin_keeps_its_place_across_picks(self):
        views = [ReplicaView("none", snapshot()) for _ in range(3)]
        picker = ReplicaPicker("round_robin", random.Random(0))

        self.assertEqual([picker.pick(views, 10) for _ in range(5)], [0, 1, 2, 0, 1])


class RouterAccountingTests(unittest.TestCase):
    def test_choose_records_the_send_at_the_decision_time(self):
        clock = Clock()
        router = make_router("round_robin", snapshot(), clock=clock)
        self.addCleanup(router.stop)
        clock.now_ns = 42

        router.choose("a", 10)

        send = router.view(0).sends["a"]
        self.assertEqual((send.prompt_tokens, send.sent_ns, send.admission_seq), (10, 42, None))

    def test_receipt_then_covering_snapshot_moves_the_send_into_the_snapshot(self):
        router = make_router("round_robin", snapshot(state_seq=1))
        self.addCleanup(router.stop)
        router.choose("a", 10)
        router.record_receipt(0, "a", 2)

        router.apply_snapshot(0, snapshot(state_seq=3, pending=10), poll_sent_ns=0)

        self.assertEqual(router.view(0).sends, {})
        self.assertEqual(router.view(0).pending_prompt_tokens(), 10)

    def test_result_takes_the_send_off_the_account(self):
        router = make_router("round_robin", snapshot(), snapshot())
        self.addCleanup(router.stop)
        router.choose("a", 10)

        router.record_result(0, "a")

        self.assertEqual(router.view(0).pending_prompt_tokens(), 0)


class PollingTests(unittest.TestCase):
    def test_start_polls_every_replica_once(self):
        stubs = [FakeStub(snapshot(pending=7)), FakeStub(snapshot(pending=9))]
        router = Router(
            [Replica(f"worker-{index}", 4, stub) for index, stub in enumerate(stubs)],
            "least_pending", "none", poll_interval_ns=3600 * 1_000_000_000,
            gateway_session="router-1", rng=random.Random(0),
        )

        router.start()
        router.stop()

        self.assertEqual([len(stub.requests) for stub in stubs], [1, 1])
        request = stubs[1].requests[0]
        self.assertEqual((request.worker_id, request.expected_worker_session), ("worker-1", 4))
        self.assertEqual(request.gateway_session, "router-1")
        self.assertEqual(router.view(1).pending_prompt_tokens(), 9)

    def test_local_count_never_polls(self):
        stubs = [FakeStub(snapshot()), FakeStub(snapshot())]
        router = Router(
            [Replica(f"worker-{index}", 1, stub) for index, stub in enumerate(stubs)],
            "local_count", "none", poll_interval_ns=1_000_000,
            gateway_session="router-1", rng=random.Random(0),
        )

        router.start()
        router.choose("a", 10)
        router.stop()

        self.assertEqual([len(stub.requests) for stub in stubs], [0, 0])
        self.assertEqual(router.poll_ns, [])

    def test_every_poll_is_timed(self):
        class TickingStub(FakeStub):
            """Moves the clock 3 ms forward while it answers."""

            def __init__(self, clock, *snapshots):
                super().__init__(*snapshots)
                self.clock = clock

            def GetWorkerState(self, request, timeout):
                self.clock.now_ns += 3_000_000
                return super().GetWorkerState(request, timeout)

        clock = Clock()
        router = Router(
            [Replica(f"worker-{index}", 1, TickingStub(clock, snapshot())) for index in range(2)],
            "least_pending", "none", poll_interval_ns=3600 * 1_000_000_000,
            gateway_session="router-1", rng=random.Random(0), clock=clock,
        )

        router.start()
        router.stop()

        self.assertEqual(router.poll_ns, [3_000_000, 3_000_000])

    def test_the_thread_applies_new_snapshots(self):
        stub = FakeStub(snapshot(state_seq=1, pending=0), snapshot(state_seq=2, pending=30))
        router = Router(
            [Replica("worker-0", 1, stub)], "least_pending", "none",
            poll_interval_ns=1_000_000, gateway_session="router-1", rng=random.Random(0),
        )
        router.start()
        stub.polled.clear()

        self.assertTrue(stub.polled.wait(timeout=5))
        router.stop()

        self.assertEqual(router.view(0).pending_prompt_tokens(), 30)

    def test_a_timed_out_poll_keeps_the_last_snapshot_and_is_counted(self):
        class SlowOnceStub(FakeStub):
            """Times out on the thread's first poll and holds its second until released."""

            def __init__(self, *snapshots):
                super().__init__(*snapshots)
                self.second_poll_started = Event()
                self.release = Event()

            def GetWorkerState(self, request, timeout):
                if len(self.requests) == 1:
                    self.requests.append(request)
                    raise RpcFailure(grpc.StatusCode.DEADLINE_EXCEEDED)
                if len(self.requests) == 2:
                    self.second_poll_started.set()
                    self.release.wait(timeout=5)
                return super().GetWorkerState(request, timeout)

        slow = SlowOnceStub(snapshot(state_seq=1, pending=10), snapshot(state_seq=2, pending=20))
        other = FakeStub(snapshot(state_seq=1, pending=5), snapshot(state_seq=2, pending=6))
        router = Router(
            [Replica("worker-0", 1, slow), Replica("worker-1", 1, other)],
            "least_pending", "none", poll_interval_ns=1_000_000,
            gateway_session="router-1", rng=random.Random(0),
        )
        router.start()

        # The thread's first round is over: worker-0 timed out, worker-1 answered.
        self.assertTrue(slow.second_poll_started.wait(timeout=5))
        self.assertEqual(router.poll_timeouts, [1, 0])
        self.assertEqual(router.view(0).pending_prompt_tokens(), 10)
        self.assertEqual(router.view(1).pending_prompt_tokens(), 6)

        slow.release.set()
        router.stop()

        self.assertEqual(router.poll_timeouts, [1, 0])
        self.assertEqual(router.view(0).pending_prompt_tokens(), 20)
        # The timed-out poll is timed too.
        self.assertGreaterEqual(len(router.poll_ns), 5)

    def test_stop_reports_a_failed_poll(self):
        class FailingStub(FakeStub):
            def __init__(self, error, *snapshots):
                super().__init__(*snapshots)
                self.error = error

            def GetWorkerState(self, request, timeout):
                if self.requests:
                    self.polled.set()
                    raise self.error
                return super().GetWorkerState(request, timeout)

        for error in (ConnectionError("replica gone"), RpcFailure(grpc.StatusCode.UNAVAILABLE)):
            with self.subTest(error=error):
                stub = FailingStub(error, snapshot())
                router = Router(
                    [Replica("worker-0", 1, stub)], "round_robin", "none",
                    poll_interval_ns=1_000_000, gateway_session="router-1",
                    rng=random.Random(0),
                )
                router.start()
                stub.polled.clear()
                self.assertTrue(stub.polled.wait(timeout=5))

                with self.assertRaises(RuntimeError) as raised:
                    router.stop()
                self.assertIs(raised.exception.__cause__, error)
                self.assertEqual(router.poll_timeouts, [0])


if __name__ == "__main__":
    unittest.main()
