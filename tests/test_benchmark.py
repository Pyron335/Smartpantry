"""Verify the benchmark's call counts, pricing, and quality denominators."""

from unittest import IsolatedAsyncioTestCase, TestCase

from ai import DEFAULT_GEMINI_MODEL, GEMINI_VARIANTS
from ai.contracts import Ticket
from ai.decision import DECISION_MODEL
from benchmark_receipts import benchmark, estimated_usd, metrics, score
from receipt_benchmark_cases import CASES


class BenchmarkReportTests(IsolatedAsyncioTestCase):
    async def test_offline_benchmark_uses_the_same_images_and_expected_calls(self):
        """Check real client hooks against the three mocked interaction routes."""
        report = await benchmark(None, GEMINI_VARIANTS, 1)
        self.assertEqual(report["mode"], "mock")
        self.assertEqual(len(report["trials"]), 15)
        self.assertEqual(sum(len(trial["calls"]) for trial in report["trials"]), 23)
        for case in CASES:
            trials = [trial for trial in report["trials"] if trial["case"] == case.id]
            self.assertEqual(len({trial["image_sha256"] for trial in trials}), 1)
            for trial in trials:
                stages = [call["stage"] for call in trial["calls"]]
                if trial["variant"] == "flash-single":
                    self.assertEqual(stages, ["combined"])
                else:
                    self.assertEqual(stages, ["extraction", "classification"] if case.lines else ["extraction"])
                self.assertTrue(all(call["estimated_usd"] is not None for call in trial["calls"]))


class BenchmarkMetricTests(TestCase):
    def test_paid_tier_estimate_charges_cached_input_and_thinking_separately(self):
        """Check representative billing fields and missing token metadata."""
        self.assertAlmostEqual(estimated_usd(DEFAULT_GEMINI_MODEL, {
            "total_input_tokens": 2000, "total_cached_tokens": 1000,
            "total_output_tokens": 500, "total_thought_tokens": 500,
        }), 0.001775)
        self.assertAlmostEqual(estimated_usd(DECISION_MODEL, {"total_input_tokens": 1000}), 0.0001)
        self.assertIsNone(estimated_usd(DEFAULT_GEMINI_MODEL, {"total_input_tokens": 1000}))

    def test_quality_penalizes_missing_lines_and_failed_classification(self):
        """Distinguish a missing product from an intentionally unassigned leaf ID."""
        case = CASES[2]
        ticket = Ticket(
            purchase_date=case.date, purchase_location=case.store,
            items=[case.lines[0].fields(), case.lines[1].fields()],
        )
        complete = metrics(score(case, ticket, False))
        partial = metrics(score(case, ticket, True))
        self.assertEqual(complete["line_precision"], 1)
        self.assertAlmostEqual(complete["line_recall"], 2 / 3)
        self.assertAlmostEqual(complete["classification_accuracy_all_lines"], 2 / 3)
        self.assertAlmostEqual(partial["classification_accuracy_all_lines"], 1 / 3)
        self.assertEqual(partial["correct_abstention_rate"], 0)
