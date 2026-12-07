"""Coordinate image extraction and text classification for a receipt."""

from asyncio import timeout
from dataclasses import dataclass
import logging
from typing import Protocol

from benchmark_trace import phase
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
    """Contain the validated ticket and whether its classification was partial."""

    ticket: Ticket
    classification_incomplete: bool


class ReceiptPipeline(Protocol):
    """Produce a validated ticket from an image, independent of the call strategy."""

    async def process(self, image: bytes, media_type: str) -> ProcessedReceipt:
        """Process the image without storing the resulting ticket."""
        ...


class CombinedReceiptExtractor(Protocol):
    """Extract and categorize a ticket in one provider operation."""

    async def extract_ticket(self, image: bytes, media_type: str) -> Ticket: ...


class CombinedReceiptProcessor:
    """Apply the combined strategy's timeout independent of its provider."""

    def __init__(self, extractor: CombinedReceiptExtractor) -> None:
        self._extractor = extractor

    async def process(self, image: bytes, media_type: str) -> ProcessedReceipt:
        with phase("combined"):
            async with timeout(STAGE_TIMEOUT_SECONDS):
                ticket = await self._extractor.extract_ticket(image, media_type)
        return ProcessedReceipt(ticket=ticket, classification_incomplete=False)


class ReceiptProcessor:
    """Coordinate receipt extraction and classification through provider interfaces."""

    def __init__(self, extractor: ReceiptExtractor, classifier: ProductClassifier) -> None:
        """Store the adapters supplied by the application's lifespan."""
        self._extractor = extractor
        self._classifier = classifier

    async def process(self, image: bytes, media_type: str) -> ProcessedReceipt:
        """Extract, classify, and merge purchase lines in their original order.

        Apply a separate timeout to each provider stage. Extraction errors propagate
        to the caller. Classification errors preserve the ticket for review.
        """
        with phase("extraction"):
            async with timeout(STAGE_TIMEOUT_SECONDS):
                receipt = await self._extractor.extract(image, media_type)

        products = [
            ClassificationProduct(line_id=line_id, normalized_name=item.normalized_name)
            for line_id, item in enumerate(receipt.items)
        ]

        incomplete = False
        classifications: dict[int, int | None] = {}
        if products:
            try:
                with phase("classification"):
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

        with phase("assemble_ticket"):
            ticket = Ticket(
                purchase_date=receipt.purchase_date,
                purchase_location=receipt.purchase_location,
                items=[
                    ReceiptItem(**item.model_dump(), subcategory_id=classifications.get(line_id))
                    for line_id, item in enumerate(receipt.items)
                ],
            )
        return ProcessedReceipt(ticket=ticket, classification_incomplete=incomplete)
