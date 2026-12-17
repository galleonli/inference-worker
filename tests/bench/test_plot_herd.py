"""The counts behind the README's herding figure, from the committed round 5b CSVs."""

import unittest

from bench.plot_herd import GROUP, PANELS, grouped, read_run, span_counts


class HerdCountTests(unittest.TestCase):
    def test_groups_count_one_replica_and_outcome(self):
        rows = [(0, "on_time")] * GROUP + [(1, "rejected"), (0, "on_time"), (0, "rejected")]

        self.assertEqual(grouped(rows, 0, "on_time"), [GROUP, 1])
        self.assertEqual(grouped(rows, 1, "rejected"), [0, 1])

    def test_the_span_went_to_replica_3_without_accounting_and_spread_with_it(self):
        (without, _), (with_seq, _) = PANELS

        self.assertEqual(
            span_counts(read_run(without)), [(0, 0), (0, 0), (0, 0), (719, 441)],
        )
        self.assertEqual(
            span_counts(read_run(with_seq)), [(181, 0), (174, 0), (160, 0), (204, 0)],
        )

    def test_every_request_met_both_slos_or_was_rejected(self):
        for name, _ in PANELS:
            with self.subTest(run=name):
                outcomes = {outcome for _, outcome in read_run(name)}
                self.assertLessEqual(outcomes, {"on_time", "rejected"})


if __name__ == "__main__":
    unittest.main()
