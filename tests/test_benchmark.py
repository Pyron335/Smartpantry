"""Verify the benchmark's request inputs, call counts, pricing, and quality denominators."""

from base64 import b64encode
from unittest import IsolatedAsyncioTestCase, TestCase

from ai import DEFAULT_GEMINI_MODEL, GEMINI_VARIANTS
from ai.contracts import Ticket
from ai.decision import DECISION_MODEL
from ai.gemini import RECEIPT_IMAGE_INSTRUCTION
from benchmark_receipts import audit_input, benchmark, estimated_usd, metrics, score
from receipt_benchmark_cases import CASES


class BenchmarkReportTests(IsolatedAsyncioTestCase):
    async def test_offline_benchmark_uses_the_same_images_and_expected_calls(self):
        """Check real client hooks against the three mocked interaction routes."""
        report = await benchmark(None, GEMINI_VARIANTS, 1)
        self.assertEqual(report["mode"], "mock")
        self.assertEqual(len(report["trials"]), 27)
        self.assertEqual(sum(len(trial["calls"]) for trial in report["trials"]), 43)
        self.assertEqual(len({trial["image_sha256"] for trial in report["trials"]}), 9)
        for case in CASES:
            trials = [trial for trial in report["trials"] if trial["case"] == case.id]
            self.assertEqual(len({trial["image_sha256"] for trial in trials}), 1)
            for trial in trials:
                stages = [call["stage"] for call in trial["calls"]]
                if trial["variant"] == "flash-single":
                    self.assertEqual(stages, ["combined"])
                else:
                    self.assertEqual(stages, ["extraction", "classification"] if case.lines else ["extraction"])
                visual = trial["calls"][0]["input"]
                self.assertEqual(visual["kind"], "image")
                self.assertEqual(visual["image_count"], 1)
                self.assertEqual(visual["mime_type"], "image/png")
                self.assertEqual(visual["sha256"], trial["image_sha256"])
                self.assertTrue(visual["generic_instruction_only"])
                for call in trial["calls"][1:]:
                    self.assertEqual(call["input"], {"kind": "text", "image_count": 0})
                self.assertTrue(all(call["estimated_usd"] is not None for call in trial["calls"]))


class BenchmarkInputTests(TestCase):
    def test_visual_audit_rejects_transcriptions_and_the_wrong_image(self):
        """Reject textual receipt data and mismatched PNG bytes before sending them."""
        image = CASES[0].image()
        inline = {"type": "image", "mime_type": "image/png", "data": b64encode(image).decode("ascii")}
        generic = {"type": "text", "text": RECEIPT_IMAGE_INSTRUCTION}
        transcript = {"type": "text", "text": CASES[0].lines[0].printed_name}
        with self.assertRaisesRegex(ValueError, "generic instruction"):
            audit_input("combined", [transcript, inline], "unused")
        with self.assertRaisesRegex(ValueError, "exact PNG bytes"):
            audit_input("extraction", [generic, inline], "wrong digest")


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
