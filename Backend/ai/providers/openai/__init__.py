"""Bind OpenAI Responses and Decisions to the receipt provider interfaces."""

from contextlib import asynccontextmanager

from httpx2 import AsyncClient

from ai_settings import Stage

from ...prompts import CLASSIFICATION_PROMPT, COMBINED_PROMPT, EXTRACTION_PROMPT
from .client import open_openai_client
from .decisions import DECISION_MODEL, DECISION_PROMPT_HASH, OpenAIDecisionClassifier
from .responses import OpenAIResponses


class OpenAISession:
    def __init__(self, client: AsyncClient) -> None:
        self._client = client

    def combined_extractor(self, model: str) -> OpenAIResponses:
        return OpenAIResponses(self._client, model)

    def extractor(self, model: str) -> OpenAIResponses:
        return OpenAIResponses(self._client, model)

    def structured_classifier(self, model: str) -> OpenAIResponses:
        return OpenAIResponses(self._client, model)

    def choice_classifier(self, model: str) -> OpenAIDecisionClassifier:
        return OpenAIDecisionClassifier(self._client, model)


class OpenAIProvider:
    def validate(self, stage: Stage, model: str) -> None:
        if stage == "choice_classification" and model != DECISION_MODEL:
            raise ValueError(f"OpenAI Decisions requires {DECISION_MODEL}.")

    def prompt_signature(self, stage: Stage) -> str:
        return {
            "combined": COMBINED_PROMPT,
            "extraction": EXTRACTION_PROMPT,
            "structured_classification": CLASSIFICATION_PROMPT,
            "choice_classification": DECISION_PROMPT_HASH,
        }[stage]

    def inference(self, stage: Stage) -> dict:
        if stage == "choice_classification":
            return {"endpoint": "decisions"}
        return {"endpoint": "responses", "store": False}

    @asynccontextmanager
    async def open(self):
        async with open_openai_client() as client:
            yield OpenAISession(client)
