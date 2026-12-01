"""A CSV file with one row per accepted record whose first output the policy predicted."""

import csv
from dataclasses import astuple, dataclass, fields
from pathlib import Path
from queue import SimpleQueue
from threading import Thread


@dataclass(frozen=True)
class PredictionRow:
    """One ended record: what the policy predicted at admission and what happened."""
    attempt_id: str
    # The policy's uncorrected predicted wait from admission to the first output.
    predicted_wait_ns: int
    # The factor the policy multiplied predicted_wait_ns by at admission.
    correction: float
    # Time from admission to the first output; None if there was none.
    actual_wait_ns: int | None
    # Deadline minus admission time; None without a deadline.
    budget_ns: int | None
    # How the record ended: completed or failed after it started, expired when
    # its deadline passed before it started, cancelled when its RPC ended first.
    ending: str


class PredictionLog:
    """Writes PredictionRows to a CSV file on a thread of its own.

    WorkerState adds a row while it holds its lock, so add() only queues the
    row and the thread does the file I/O. close() writes what is queued and
    closes the file. An empty field in the file stands for None.
    """

    def __init__(self, path: Path):
        self._file = path.open("w", newline="", encoding="utf-8")
        self._writer = csv.writer(self._file)
        self._writer.writerow(field.name for field in fields(PredictionRow))
        # None tells the thread to stop.
        self._rows: SimpleQueue[PredictionRow | None] = SimpleQueue()
        self._thread = Thread(target=self._write_rows, name="prediction-log")
        self._thread.start()

    def add(self, row: PredictionRow) -> None:
        self._rows.put(row)

    def close(self) -> None:
        self._rows.put(None)
        self._thread.join()
        self._file.close()

    def _write_rows(self) -> None:
        while (row := self._rows.get()) is not None:
            self._writer.writerow(astuple(row))
