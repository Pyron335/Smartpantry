"""Select the receipt extraction provider from server configuration."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from os import getenv

from .contracts import ReceiptExtractor
from .gemini import open_gemini_extractor


@asynccontextmanager
async def configured_extractor() -> AsyncIterator[ReceiptExtractor | None]:
    """Open the configured adapter once during server startup.

    Reads ``SMARTPRINT_AI_PROVIDER``, ``GEMINI_API_KEY``, and
    ``SMARTPRINT_GEMINI_MODEL`` from the process environment.

    Yields
    ------
    ReceiptExtractor | None
        The active adapter, or ``None`` for photo validation mode.

    Raises
    ------
    RuntimeError
        If the selected provider is unknown or its configuration is incomplete.
    """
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

        model = getenv("SMARTPRINT_GEMINI_MODEL", "").strip() or "gemini-3.1-flash-lite"
        async with open_gemini_extractor(api_key, model) as extractor:
            yield extractor
        return

    raise RuntimeError("SMARTPRINT_AI_PROVIDER must be 'none' or 'gemini'.")
