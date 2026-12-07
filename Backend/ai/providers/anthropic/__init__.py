"""Bind Claude Haiku and Sonnet to the common receipt strategies."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from httpx2 import AsyncClient

from ai_settings import Stage
from benchmark_trace import fingerprint

from ...prompts import CLASSIFICATION_PROMPT, COMBINED_PROMPT, EXTRACTION_PROMPT
from .client import API_VERSION, open_anthropic_client
from .messages import MAX_OUTPUT_TOKENS, ClaudeMessages, EnumClassificationBatch, message_format


class AnthropicSession:
    def __init__(self, client: AsyncClient) -> None:
        self._client = client

    def combined_extractor(self, model: str) -> ClaudeMessages:
        return ClaudeMessages(self._client, model)

    def extractor(self, model: str) -> ClaudeMessages:
        return ClaudeMessages(self._client, model)

    def structured_classifier(self, model: str) -> ClaudeMessages:
        return ClaudeMessages(self._client, model)

    def choice_classifier(self, model: str) -> ClaudeMessages:
        return ClaudeMessages(self._client, model, EnumClassificationBatch)


class AnthropicProvider:
    def validate(self, stage: Stage, model: str) -> None:
        if not model.startswith(("claude-haiku-", "claude-sonnet-")):
            raise ValueError("Use a Claude Haiku or Claude Sonnet model that supports structured outputs.")

    def prompt_signature(self, stage: Stage) -> str:
        return {
            "combined": COMBINED_PROMPT,
            "extraction": EXTRACTION_PROMPT,
            "structured_classification": CLASSIFICATION_PROMPT,
            "choice_classification": fingerprint([CLASSIFICATION_PROMPT, message_format(EnumClassificationBatch)]),
        }[stage]

    def inference(self, stage: Stage) -> dict:
        return {"endpoint": "messages", "api_version": API_VERSION, "max_tokens": MAX_OUTPUT_TOKENS,
                "effort": "model_default", "output_format": "enum" if stage == "choice_classification" else "json_schema"}

    @asynccontextmanager
    async def open(self) -> AsyncIterator[AnthropicSession]:
        async with open_anthropic_client() as client:
            yield AnthropicSession(client)
