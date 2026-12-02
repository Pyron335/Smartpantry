"""Verify deterministic merging without contacting an AI provider."""

from decimal import Decimal
from unittest import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock

from ai.contracts import Classification, ExtractedProduct, ExtractedReceipt
from ai.processor import ReceiptProcessor


class ReceiptProcessorTests(IsolatedAsyncioTestCase):
    async def test_merge_discards_ambiguous_mappings_and_preserves_original_data(self):
        milk = ExtractedProduct(
            name="Leche", normalized_name="Leche", quantity=2, weight_kg=None,
            line_total=Decimal("1.90"),
        )
        extracted = ExtractedReceipt(
            purchase_date=None,
            purchase_location="Example store",
            items=[milk.model_copy(update={"quantity": quantity}) for quantity in range(1, 6)],
        )
        before_processing = extracted.model_dump()
        extractor = AsyncMock()
        extractor.extract.return_value = extracted
        classifier = AsyncMock()
        classifier.classify.return_value = [
            Classification(line_id=4, subcategory_id=72),
            Classification(line_id=0, subcategory_id=72),
            Classification(line_id=0, subcategory_id=27),
            Classification(line_id=1, subcategory_id=99999),
            Classification(line_id=3, subcategory_id=None),
            Classification(line_id=99, subcategory_id=27),
        ]

        result = await ReceiptProcessor(extractor, classifier).process(b"image", "image/jpeg")

        extractor.extract.assert_awaited_once_with(b"image", "image/jpeg")
        classifier.classify.assert_awaited_once_with([
            {"line_id": line_id, "normalized_name": "Leche"} for line_id in range(5)
        ])
        self.assertTrue(result.classification_incomplete)
        self.assertEqual(extracted.model_dump(), before_processing)
        self.assertEqual(result.ticket.purchase_location, "Example store")
        self.assertEqual([item.quantity for item in result.ticket.items], [1, 2, 3, 4, 5])
        self.assertEqual([item.subcategory_id for item in result.ticket.items], [None, None, None, None, 72])
        self.assertTrue(all(item.line_total == Decimal("1.90") for item in result.ticket.items))

    async def test_explicit_null_is_a_complete_classification_for_an_ambiguous_item(self):
        extractor = AsyncMock()
        extractor.extract.return_value = ExtractedReceipt(
            purchase_date=None,
            purchase_location=None,
            items=[ExtractedProduct(
                name="PROD OFERTA", normalized_name=None, quantity=1, weight_kg=None,
                line_total=Decimal("2.00"),
            )],
        )
        classifier = AsyncMock()
        classifier.classify.return_value = [Classification(line_id=0, subcategory_id=None)]

        result = await ReceiptProcessor(extractor, classifier).process(b"image", "image/jpeg")

        classifier.classify.assert_awaited_once_with([
            {"line_id": 0, "normalized_name": None, "original_name": "PROD OFERTA"}
        ])
        self.assertFalse(result.classification_incomplete)
        self.assertEqual(result.ticket.items[0].review_reasons, ["missing_subcategory"])
