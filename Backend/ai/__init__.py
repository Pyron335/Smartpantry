"""Connect the configured AI adapters to the receipt processor."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from os import getenv

from .gemini import GeminiProductClassifier, GeminiReceiptExtractor, open_gemini_client
from .processor import ReceiptProcessor


DEFAULT_GEMINI_MODEL = "gemini-3.1-flash-lite"


def gemini_extraction_model() -> str:
    """Resolve the extraction model from its override, the legacy setting, or the default."""
    return (
        getenv("SMARTPRINT_GEMINI_EXTRACTION_MODEL", "").strip()
        or getenv("SMARTPRINT_GEMINI_MODEL", "").strip()
        or DEFAULT_GEMINI_MODEL
    )


@asynccontextmanager
async def configured_processor() -> AsyncIterator[ReceiptProcessor | None]:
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
        async with open_gemini_client(api_key) as client:
            yield ReceiptProcessor(
                GeminiReceiptExtractor(client, extraction_model),
                GeminiProductClassifier(client, classification_model),
            )
        return

    raise RuntimeError("SMARTPRINT_AI_PROVIDER must be 'none' or 'gemini'.")
