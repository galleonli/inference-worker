import unittest

from bench.engine_metrics import WaitingSampler, quantile, run_buckets, summarize
from bench.fake_engine import FakeEngine


def snapshot(ttft_buckets, preemptions=0):
    lines = [
        f'vllm:time_to_first_token_seconds_bucket{{le="{bound}",model_name="m"}} {count}'
        for bound, count in ttft_buckets
    ]
    lines.append(f'vllm:num_preemptions_total{{model_name="m"}} {preemptions}')
    return "\n".join(lines) + "\n"


class EngineMetricsTests(unittest.TestCase):
    def test_run_buckets_subtract_the_earlier_snapshot(self):
        before = snapshot([("0.1", 5), ("1.0", 5), ("+Inf", 5)])
        after = snapshot([("0.1", 5), ("1.0", 15), ("+Inf", 15)])

        self.assertEqual(
            run_buckets(before, after, "vllm:time_to_first_token_seconds"),
            [(0.1, 0), (1.0, 10), (float("inf"), 10)],
        )

    def test_quantile_interpolates_inside_its_bucket(self):
        cumulative = [(0.1, 0), (1.0, 10), (float("inf"), 10)]

        self.assertAlmostEqual(quantile(cumulative, 0.5), 0.55)
        self.assertIsNone(quantile([(1.0, 0), (float("inf"), 0)], 0.5))

    def test_quantile_in_the_overflow_bucket_is_the_largest_finite_bound(self):
        self.assertEqual(quantile([(1.0, 1), (float("inf"), 10)], 0.99), 1.0)

    def test_summary_reports_milliseconds_and_preemptions(self):
        before = snapshot([("0.1", 0), ("1.0", 0), ("+Inf", 0)], preemptions=2)
        after = snapshot([("0.1", 0), ("1.0", 10), ("+Inf", 10)], preemptions=5)

        summary = summarize(before, after)

        self.assertEqual(summary["time_to_first_token_count"], 10)
        self.assertAlmostEqual(summary["time_to_first_token_p50_ms"], 550)
        self.assertEqual(summary["preemptions"], 3)
        self.assertIsNone(summary["inter_token_latency_p50_ms"])

    def test_summary_counts_engine_admission_rejections(self):
        line = 'vllm:admission_rejections_total{{model_name="m",reason="{}"}} {}\n'
        before = line.format("max_num_queued_reqs", 1) + line.format("max_num_queued_tokens", 0)
        after = line.format("max_num_queued_reqs", 4) + line.format("max_num_queued_tokens", 2)

        self.assertEqual(summarize(before, after)["admission_rejections"], 5)


class WaitingSamplerTests(unittest.TestCase):
    def test_sampler_reports_the_largest_waiting_count(self):
        engine = FakeEngine()
        engine.start()
        self.addCleanup(engine.stop)
        engine.waiting = 3

        with WaitingSampler(engine.url) as sampler:
            pass

        self.assertEqual(sampler.summary(), {"max_waiting": 3, "waiting_sample_share": 1.0})


if __name__ == "__main__":
    unittest.main()
