"""Read the engine's own latency histograms from vllm serve's /metrics.

compare_policies.py saves the lines of ENGINE_METRICS before and after each
llm-v1 run. The difference of two snapshots is the histogram of that run
alone, and its percentiles can be set against the TTFT and TPOT the replay
client measured. The engine times a request from when its API server receives
it, so the client's TTFT also includes the worker, the gRPC call, and the
transfer of the outcome. vllm:request_time_per_output_token_seconds is the
per-request mean gap between tokens, which is how the client defines TPOT;
vllm:inter_token_latency_seconds counts every gap separately.
"""

import argparse
import http.client
from pathlib import Path
from threading import Event, Thread
from time import monotonic, sleep
from urllib.parse import urlsplit


ENGINE_METRICS = (
    "vllm:time_to_first_token_seconds", "vllm:inter_token_latency_seconds",
    "vllm:request_time_per_output_token_seconds", "vllm:request_queue_time_seconds",
    "vllm:num_preemptions_total", "vllm:admission_rejections_total",
    "vllm:request_success_total", "vllm:num_requests_running", "vllm:num_requests_waiting",
)
HISTOGRAMS = ENGINE_METRICS[:4]
IDLE_TIMEOUT_S = 60
IDLE_POLL_S = 0.2
WAITING_SAMPLE_INTERVAL_S = 0.5


def fetch(engine_url: str) -> str:
    """Return the lines of ENGINE_METRICS from the engine's /metrics."""
    parts = urlsplit(engine_url)
    connection = http.client.HTTPConnection(parts.hostname, parts.port or 80, timeout=10)
    try:
        connection.request("GET", "/metrics")
        text = connection.getresponse().read().decode()
    finally:
        connection.close()
    return "".join(
        line + "\n" for line in text.splitlines() if line.startswith(ENGINE_METRICS)
    )


def total(text: str, name: str) -> float:
    """Return the sum of name's samples over all label sets."""
    return sum(
        float(line.rsplit(" ", 1)[1]) for line in text.splitlines()
        if line.split("{", 1)[0].split(" ", 1)[0] == name
    )


def wait_until_idle(engine_url: str) -> None:
    """Return once the engine has no running or waiting requests.

    Raises TimeoutError if it is still busy after IDLE_TIMEOUT_S, since a run
    that starts then would share the engine with the previous one.
    """
    start = monotonic()
    while monotonic() - start < IDLE_TIMEOUT_S:
        text = fetch(engine_url)
        if total(text, "vllm:num_requests_running") + total(text, "vllm:num_requests_waiting") == 0:
            return
        sleep(IDLE_POLL_S)
    raise TimeoutError("the engine still has requests from an earlier run")


def buckets(text: str, name: str) -> list[tuple[float, float]]:
    """Return name's cumulative (upper bound, count) buckets, summed over label sets."""
    counts = {}
    for line in text.splitlines():
        if not line.startswith(f"{name}_bucket{{"):
            continue
        labels, value = line.rsplit(" ", 1)
        bound = labels.split('le="', 1)[1].split('"', 1)[0]
        counts[float(bound)] = counts.get(float(bound), 0) + float(value)
    return sorted(counts.items())


def run_buckets(before: str, after: str, name: str) -> list[tuple[float, float]]:
    """Return the cumulative buckets of the requests recorded between two snapshots."""
    earlier = dict(buckets(before, name))
    return [(bound, count - earlier.get(bound, 0)) for bound, count in buckets(after, name)]


def quantile(cumulative: list[tuple[float, float]], fraction: float) -> float | None:
    """Return the quantile by linear interpolation inside its bucket, as Prometheus does.

    A quantile that falls in the +Inf bucket returns the largest finite bound.
    """
    if not cumulative or cumulative[-1][1] == 0:
        return None
    rank = fraction * cumulative[-1][1]
    lower_bound, lower_count = 0.0, 0.0
    for bound, count in cumulative:
        if count >= rank:
            if bound == float("inf"):
                return lower_bound
            if count == lower_count:
                return bound
            share = (rank - lower_count) / (count - lower_count)
            return lower_bound + (bound - lower_bound) * share
        lower_bound, lower_count = bound, count
    return lower_bound


def _short_name(histogram: str) -> str:
    return histogram.removeprefix("vllm:").removesuffix("_seconds")


SUMMARY_FIELDS = [
    f"{_short_name(name)}_{statistic}" for name in HISTOGRAMS
    for statistic in ("count", "p50_ms", "p95_ms", "p99_ms")
] + ["preemptions", "admission_rejections"]


def summarize(before: str, after: str) -> dict:
    """Return SUMMARY_FIELDS for one run: each histogram's count and p50/p95/p99 in ms."""
    summary = {}
    for name in HISTOGRAMS:
        cumulative = run_buckets(before, after, name)
        short = _short_name(name)
        summary[f"{short}_count"] = cumulative[-1][1] if cumulative else 0
        for percent in (50, 95, 99):
            value = quantile(cumulative, percent / 100)
            summary[f"{short}_p{percent}_ms"] = None if value is None else value * 1000
    for field, name in (
        ("preemptions", "vllm:num_preemptions_total"),
        # Requests the engine answered with HTTP 503 because of its queue limits.
        ("admission_rejections", "vllm:admission_rejections_total"),
    ):
        summary[field] = total(after, name) - total(before, name)
    return summary


class WaitingSampler:
    """Samples the engine's waiting-request gauge on a background thread.

    Use it as a context manager around a run. It samples once on entry, every
    WAITING_SAMPLE_INTERVAL_S, and once on exit. A request the engine has just
    received counts as waiting until its next scheduling step, so a few
    samples above zero do not by themselves mean requests queued in the
    engine.
    """

    def __init__(self, engine_url: str):
        self._engine_url = engine_url
        self._stop = Event()
        self._thread = Thread(target=self._run, name="engine-waiting-sampler", daemon=True)
        self.samples = []

    def __enter__(self) -> "WaitingSampler":
        self._sample()
        self._thread.start()
        return self

    def __exit__(self, *exc_info) -> None:
        self._stop.set()
        self._thread.join()
        self._sample()

    def _run(self) -> None:
        while not self._stop.wait(WAITING_SAMPLE_INTERVAL_S):
            self._sample()

    def _sample(self) -> None:
        self.samples.append(total(fetch(self._engine_url), "vllm:num_requests_waiting"))

    def summary(self) -> dict:
        """Return the largest waiting count seen and the share of samples above zero."""
        return {
            "max_waiting": max(self.samples),
            "waiting_sample_share": sum(sample > 0 for sample in self.samples) / len(self.samples),
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--before", type=Path, required=True)
    parser.add_argument("--after", type=Path, required=True)
    args = parser.parse_args()
    summary = summarize(args.before.read_text(), args.after.read_text())
    for key, value in summary.items():
        print(f"{key}: {value}")


if __name__ == "__main__":
    main()
