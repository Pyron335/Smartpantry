"""Bind the Google Gemini transport to the receipt provider interfaces."""

from contextlib import asynccontextmanager
from os import getenv

from httpx2 import AsyncClient

from ai_settings import Stage

from ...prompts import CLASSIFICATION_PROMPT, COMBINED_PROMPT, EXTRACTION_PROMPT
from .decision import DECISION_MODEL, DECISION_PROMPT_HASH, GeminiDecisionClassifier
from .gemini import (
    GeminiCombinedExtractor,
    GeminiProductClassifier,
    GeminiReceiptExtractor,
    open_gemini_client,
)


class GoogleSession:
    def __init__(self, client: AsyncClient) -> None:
        self._client = client

    def combined_extractor(self, model: str) -> GeminiCombinedExtractor:
        return GeminiCombinedExtractor(self._client, model)

    def extractor(self, model: str) -> GeminiReceiptExtractor:
        return GeminiReceiptExtractor(self._client, model)

    def structured_classifier(self, model: str) -> GeminiProductClassifier:
        return GeminiProductClassifier(self._client, model)

    def choice_classifier(self, model: str) -> GeminiDecisionClassifier:
        return GeminiDecisionClassifier(self._client)


class GoogleProvider:
    def validate(self, stage: Stage, model: str) -> None:
        is_decision = model.removeprefix("models/") == DECISION_MODEL
        if stage == "choice_classification" and model != DECISION_MODEL:
            raise ValueError(f"Google choice classification requires {DECISION_MODEL}.")
        if stage != "choice_classification" and is_decision:
            raise ValueError(f"{DECISION_MODEL} only supports choice classification.")

    def prompt_signature(self, stage: Stage) -> str:
        return {
            "combined": COMBINED_PROMPT,
            "extraction": EXTRACTION_PROMPT,
            "structured_classification": CLASSIFICATION_PROMPT,
            "choice_classification": DECISION_PROMPT_HASH,
        }[stage]

    def inference(self, stage: Stage) -> dict:
        if stage == "choice_classification":
            return {}
        return {"temperature": None, "store_interactions": False}

    @asynccontextmanager
    async def open(self):
        api_key = getenv("GEMINI_API_KEY", "").strip()
        if not api_key:
            raise RuntimeError(
                "GEMINI_API_KEY is missing from this process. "
                "For local use, run python run_gemini.py to enter the key securely."
            )
        async with open_gemini_client(api_key) as client:
            yield GoogleSession(client)
