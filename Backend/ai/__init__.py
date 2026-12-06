"""Connect the configured AI adapters to the receipt processor."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from os import getenv

from httpx2 import AsyncClient

from .decision import GeminiDecisionClassifier
from .gemini import GeminiCombinedProcessor, GeminiProductClassifier, GeminiReceiptExtractor, open_gemini_client
from .processor import ReceiptPipeline, ReceiptProcessor
from .variant import DEFAULT_VARIANT


DEFAULT_GEMINI_MODEL = "gemini-3.1-flash-lite"
GEMINI_VARIANTS = ("flash-single", "flash-two-calls", "flash-decision")


def gemini_extraction_model() -> str:
    """Resolve the extraction model from its override, the legacy setting, or the default."""
    return (
        getenv("SMARTPRINT_GEMINI_EXTRACTION_MODEL", "").strip()
        or getenv("SMARTPRINT_GEMINI_MODEL", "").strip()
        or DEFAULT_GEMINI_MODEL
    )


def build_gemini_processor(
    client: AsyncClient,
    variant: str,
    extraction_model: str = DEFAULT_GEMINI_MODEL,
    classification_model: str = DEFAULT_GEMINI_MODEL,
) -> ReceiptPipeline:
    """Construct the same pipeline for the upload API and benchmark runner."""
    if variant == "flash-single":
        return GeminiCombinedProcessor(client, extraction_model)
    extractor = GeminiReceiptExtractor(client, extraction_model)
    if variant == "flash-two-calls":
        return ReceiptProcessor(extractor, GeminiProductClassifier(client, classification_model))
    if variant == "flash-decision":
        return ReceiptProcessor(extractor, GeminiDecisionClassifier(client))
    raise ValueError(f"Unknown Gemini pipeline {variant!r}. Expected one of {', '.join(GEMINI_VARIANTS)}.")


@asynccontextmanager
async def configured_processor() -> AsyncIterator[ReceiptPipeline | None]:
    """Yield a processor sharing one Gemini client, or None in photo validation mode."""
    provider = getenv("SMARTPRINT_AI_PROVIDER", "none").strip().lower()
    if provider == "none":
        yield None
        return

    if provider == "gemini":
        api_key = getenv("GEMINI_API_KEY", "").strip()
        if not api_key:
            raise RuntimeError(
                "GEMINI_API_KEY is missing from this process. "
                "For local use, run python run_gemini.py to enter the key securely."
            )

        extraction_model = gemini_extraction_model()
        classification_model = (
            getenv("SMARTPRINT_GEMINI_CLASSIFICATION_MODEL", "").strip() or DEFAULT_GEMINI_MODEL
        )
        variant = getenv("SMARTPRINT_GEMINI_VARIANT", "").strip() or DEFAULT_VARIANT
        async with open_gemini_client(api_key) as client:
            yield build_gemini_processor(client, variant, extraction_model, classification_model)
        return

    raise RuntimeError("SMARTPRINT_AI_PROVIDER must be 'none' or 'gemini'.")
