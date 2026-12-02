"""Coordinate image extraction and text classification for a receipt."""

from asyncio import timeout
from dataclasses import dataclass
import logging

from catalog import SUBCATEGORY_IDS

from .contracts import (
    ClassificationProduct,
    ProductClassifier,
    ReceiptExtractionError,
    ReceiptExtractor,
    ReceiptItem,
    Ticket,
)


logger = logging.getLogger(__name__)
STAGE_TIMEOUT_SECONDS = 30


@dataclass(frozen=True)
class ProcessedReceipt:
    ticket: Ticket
    classification_incomplete: bool


class ReceiptProcessor:
    def __init__(self, extractor: ReceiptExtractor, classifier: ProductClassifier) -> None:
        self._extractor = extractor
        self._classifier = classifier

    async def process(self, image: bytes, media_type: str) -> ProcessedReceipt:
        """Return validated purchase data even if classification cannot be completed."""
        async with timeout(STAGE_TIMEOUT_SECONDS):
            receipt = await self._extractor.extract(image, media_type)

        products: list[ClassificationProduct] = []
        for line_id, item in enumerate(receipt.items):
            product = ClassificationProduct(line_id=line_id, normalized_name=item.normalized_name)
            if item.name is not None and item.name != item.normalized_name:
                product["original_name"] = item.name
            products.append(product)

        incomplete = False
        classifications: dict[int, int | None] = {}
        if products:
            try:
                async with timeout(STAGE_TIMEOUT_SECONDS):
                    proposals = await self._classifier.classify(products)
            except ReceiptExtractionError as error:
                logger.warning("Receipt classification failed. %s", error)
                incomplete = True
            except TimeoutError:
                logger.warning("Receipt classification timed out.")
                incomplete = True
            else:
                for proposal in proposals:
                    line_id = proposal.line_id
                    if not 0 <= line_id < len(products):
                        incomplete = True
                        continue
                    subcategory = proposal.subcategory_id
                    if line_id in classifications or (subcategory is not None and subcategory not in SUBCATEGORY_IDS):
                        incomplete = True
                        subcategory = None
                    classifications[line_id] = subcategory

                if incomplete or len(classifications) != len(products):
                    logger.warning("Receipt classification contained missing or invalid entries.")
                    incomplete = True

        ticket = Ticket(
            purchase_date=receipt.purchase_date,
            purchase_location=receipt.purchase_location,
            items=[
                ReceiptItem(**item.model_dump(), subcategory_id=classifications.get(line_id))
                for line_id, item in enumerate(receipt.items)
            ],
        )
        return ProcessedReceipt(ticket=ticket, classification_incomplete=incomplete)
