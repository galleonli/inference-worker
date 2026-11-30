"""Worker execution loop and a controllable synthetic workload."""

from collections.abc import Callable
from threading import Event
from time import sleep

from .state import Attempt, ExecutionOutcome, WorkerState


def run_next(
    state: WorkerState, execute: Callable[[Attempt], bytes],
    block: bool = False,
) -> ExecutionOutcome | None:
    attempt = state.start(block=block)
    if attempt is None:
        return None
    try:
        output = execute(attempt)
        if not isinstance(output, bytes):
            raise TypeError("executor must return bytes")
    except Exception as error:
        return state.finish(attempt.attempt_id, error=f"{type(error).__name__}: {error}")
    return state.finish(attempt.attempt_id, output=output)


def run_worker(state: WorkerState, execute: Callable[[Attempt], bytes]) -> None:
    """Execute tasks until the state is closed and its queue is empty."""
    while True:
        outcome = run_next(state, execute, block=True)
        if outcome is None:
            return


def execute_synthetic(
    attempt: Attempt, *, started: Event | None = None,
    release: Event | None = None, finished: Event | None = None,
) -> bytes:
    """Wait for the estimated duration, then echo the input. Events are test hooks."""
    if started is not None:
        started.set()
    try:
        if release is not None:
            release.wait()
        sleep(attempt.estimated_work_ns / 1_000_000_000)
        return attempt.payload
    finally:
        if finished is not None:
            finished.set()
