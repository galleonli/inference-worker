from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from bench.synthetic.replay import validate_workload
from bench.trace.burstgpt import (
    MAX_WORK_NS, TraceRequest, build_llm_workload, build_workload, estimate_work_ns,
    read_trace, select_window,
)


TRACE_CSV = """Timestamp,Model,Request tokens,Response tokens,Total tokens,Log Type
5,ChatGPT,472,18,490,Conversation log
45,GPT-4,1087,230,1317,API log
60,ChatGPT,10,0,10,Conversation log
"""


def build(window, **overrides):
    settings = dict(
        start_s=0, duration_s=10, rate_per_second=1,
        ns_per_prompt_token=1_000, ns_per_output_token=10_000, timeout_ms=1000,
    )
    settings.update(overrides)
    return build_workload(window, **settings)


class TraceReadingTests(unittest.TestCase):
    def test_reads_timestamp_and_token_columns(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "trace.csv"
            path.write_text(TRACE_CSV, encoding="utf-8")

            trace = read_trace(path)

        self.assertEqual(trace, [
            TraceRequest(5.0, 472, 18),
            TraceRequest(45.0, 1087, 230),
            TraceRequest(60.0, 10, 0),
        ])

    def test_window_includes_start_and_excludes_end(self):
        trace = [TraceRequest(timestamp_s, 1, 1) for timestamp_s in (9, 10, 15, 20)]

        window = select_window(trace, start_s=10, duration_s=10)

        self.assertEqual([request.timestamp_s for request in window], [10, 15])


class WorkloadTests(unittest.TestCase):
    def test_rate_scaling_sets_window_and_keeps_relative_arrivals(self):
        window = [TraceRequest(timestamp_s, 1, 1) for timestamp_s in (100, 101, 105, 108)]

        workload = build(window, start_s=100, duration_s=10, rate_per_second=2)

        # Four requests at two per second span two seconds.
        self.assertEqual(workload["window_ns"], 2_000_000_000)
        self.assertEqual(
            [request["arrival_ns"] for request in workload["requests"]],
            [0, 200_000_000, 1_000_000_000, 1_600_000_000],
        )

    def test_work_is_linear_in_prompt_and_output_tokens(self):
        request = TraceRequest(0, prompt_tokens=200, output_tokens=30)

        work_ns = estimate_work_ns(request, ns_per_prompt_token=1_000, ns_per_output_token=10_000)

        self.assertEqual(work_ns, 200 * 1_000 + 30 * 10_000)

    def test_work_above_executor_limit_is_capped_and_counted(self):
        window = [TraceRequest(0, 1, 1), TraceRequest(1, 1, 1_000_000)]

        workload = build(window, ns_per_output_token=10_000)

        work = [request["estimated_work_ns"] for request in workload["requests"]]
        self.assertEqual(work, [11_000, MAX_WORK_NS])
        self.assertEqual(workload["capped_work_count"], 1)

    def test_requests_keep_token_counts_and_conversion_settings(self):
        workload = build([TraceRequest(0, 472, 18)])

        request = workload["requests"][0]
        self.assertEqual((request["prompt_tokens"], request["output_tokens"]), (472, 18))
        self.assertEqual(request["deadline_ns"], request["arrival_ns"] + 1_000_000_000)
        self.assertEqual(
            (workload["ns_per_prompt_token"], workload["ns_per_output_token"]),
            (1_000, 10_000),
        )

    def test_workload_passes_replay_validation(self):
        window = [TraceRequest(timestamp_s, 50, 5) for timestamp_s in (0, 0, 3, 9)]

        workload = build(window)

        validate_workload(workload)

    def test_empty_window_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "no requests"):
            build([])


def build_llm(window, **overrides):
    settings = dict(
        start_s=0, duration_s=10, rate_per_second=1, ttft_slo_ms=2_000, tpot_slo_ms=50,
        timeout_ms=300_000, max_model_len=4096,
    )
    settings.update(overrides)
    return build_llm_workload(window, **settings)


class LlmWorkloadTests(unittest.TestCase):
    def test_deadline_is_arrival_plus_ttft_slo(self):
        workload = build_llm([TraceRequest(0, 472, 18), TraceRequest(5, 10, 3)])

        request = workload["requests"][1]
        self.assertEqual(workload["artifact_id"], "llm-v1")
        self.assertEqual(request["deadline_ns"], request["arrival_ns"] + 2_000_000_000)
        self.assertEqual(request["finish_deadline_ns"], request["arrival_ns"] + 300_000_000_000)
        self.assertEqual((request["prompt_tokens"], request["output_tokens"]), (10, 3))
        self.assertEqual(workload["ttft_slo_ns"], 2_000_000_000)
        self.assertEqual(workload["tpot_slo_ns"], 50_000_000)

    def test_arrivals_match_the_synthetic_scaling(self):
        window = [TraceRequest(timestamp_s, 1, 1) for timestamp_s in (100, 101, 105, 108)]

        llm = build_llm(window, start_s=100, rate_per_second=2)
        synthetic = build(window, start_s=100, rate_per_second=2)

        self.assertEqual(llm["window_ns"], synthetic["window_ns"])
        self.assertEqual(
            [request["arrival_ns"] for request in llm["requests"]],
            [request["arrival_ns"] for request in synthetic["requests"]],
        )

    def test_token_counts_are_clamped_to_what_the_engine_can_serve(self):
        window = [TraceRequest(0, 0, 5), TraceRequest(1, 4000, 200), TraceRequest(2, 10, 10)]

        workload = build_llm(window, max_model_len=4096)

        tokens = [(r["prompt_tokens"], r["output_tokens"]) for r in workload["requests"]]
        self.assertEqual(tokens, [(1, 5), (3896, 200), (10, 10)])
        self.assertEqual(workload["adjusted_token_count"], 2)

    def test_failed_requests_are_left_out_before_scaling(self):
        window = [TraceRequest(0, 50, 0), TraceRequest(1, 40, 7), TraceRequest(3, 10, 0),
                  TraceRequest(4, 10, 10)]

        workload = build_llm(window, duration_s=5, rate_per_second=1)

        self.assertEqual(workload["failed_request_count"], 2)
        self.assertEqual(workload["count"], 2)
        self.assertEqual(workload["window_ns"], 2_000_000_000)
        self.assertEqual([r["output_tokens"] for r in workload["requests"]], [7, 10])

    def test_llm_workload_passes_replay_validation(self):
        workload = build_llm([TraceRequest(timestamp_s, 50, 5) for timestamp_s in (0, 0, 3, 9)])

        validate_workload(workload)


if __name__ == "__main__":
    unittest.main()
