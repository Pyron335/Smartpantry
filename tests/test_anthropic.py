"""Verify interchangeable Claude models across receipt stages with mocked HTTP."""

import asyncio
from functools import partial
import json

from httpx2 import AsyncClient, MockTransport, Response
import pytest

from ai import PROVIDERS, open_runtime
from ai.contracts import ReceiptExtractionError
from ai.providers.anthropic import AnthropicSession, client as anthropic_client
from ai.providers.anthropic.messages import ClaudeMessages
from ai.providers.google import gemini
from ai.providers.openai import client as openai_client
from ai_settings import AIProfile
from benchmarks.tests.mock_worker import anthropic_provider, openai_provider, provider as google_provider
from catalog import SUBCATEGORY_IDS


HAIKU = {"provider": "anthropic", "model": "claude-haiku-5-5"}
SONNET = {"provider": "anthropic", "model": "claude-sonnet-5-5"}
GOOGLE = {"provider": "google", "model": "gemini-3.1-flash-lite"}
OPENAI = {"provider": "openai", "model": "gpt-5.4-mini-2026-03-17"}
BASE_URL = "https://api.anthropic.com/v1/"


@pytest.fixture
def observed_requests(monkeypatch):
    observed = []

    def recording(handler, provider):
        def send(request):
            observed.append((provider, json.loads(request.content)))
            return handler(request)
        return send

    monkeypatch.setenv("ANTHROPIC_API_KEY", "mock-anthropic-only")
    monkeypatch.setenv("GEMINI_API_KEY", "mock-provider-only")
    monkeypatch.setenv("OPENAI_API_KEY", "mock-openai-only")
    for adapter, handler, provider in (
        (anthropic_client, anthropic_provider, "anthropic"),
        (gemini, google_provider, "google"),
        (openai_client, openai_provider, "openai"),
    ):
        monkeypatch.setattr(adapter, "AsyncClient",
                            partial(AsyncClient, transport=MockTransport(recording(handler, provider))))
    return observed


@pytest.mark.parametrize("binding", [HAIKU, SONNET])
def test_claude_combined_and_visual_extraction(binding, observed_requests):
    async def run():
        profile = AIProfile.model_validate({"strategy": "combined", "image": binding})
        async with open_runtime(profile, PROVIDERS) as runtime:
            combined = await runtime.processor.process(b"image", "image/jpeg")
        async with PROVIDERS["anthropic"].open() as session:
            extracted = await session.extractor(binding["model"]).extract(b"image", "image/jpeg")
        assert combined.ticket.items[0].subcategory_id == 72
        assert extracted.items[0].normalized_name == "Leche"
        assert not hasattr(extracted.items[0], "subcategory_id")

    asyncio.run(run())
    assert [payload["model"] for _, payload in observed_requests] == [binding["model"], binding["model"]]
    for _, payload in observed_requests:
        image = payload["messages"][0]["content"][1]["source"]
        assert image["media_type"] == "image/jpeg" and image["data"] == "aW1hZ2U="


@pytest.mark.parametrize("strategy", ["split_structured", "split_choice"])
@pytest.mark.parametrize(("image", "classification"), [
    (HAIKU, SONNET), (SONNET, HAIKU),
    (HAIKU, GOOGLE), (GOOGLE, HAIKU), (SONNET, GOOGLE), (GOOGLE, SONNET),
    (HAIKU, OPENAI), (OPENAI, HAIKU), (SONNET, OPENAI), (OPENAI, SONNET),
])
def test_profiles_mix_model_bindings_in_either_order(strategy, image, classification, observed_requests):
    selected = classification
    if strategy == "split_choice":
        choice_models = {"google": "gemini-decision-1", "openai": "gpt-6-luna"}
        if classification["provider"] in choice_models:
            selected = classification | {"model": choice_models[classification["provider"]]}
    profile = AIProfile.model_validate({"strategy": strategy, "image": image, "classification": selected})

    async def run():
        async with open_runtime(profile, PROVIDERS) as runtime:
            result = await runtime.processor.process(b"image", "image/png")
            assert runtime.metadata["profile"] == profile.model_dump()
            assert result.ticket.items[0].subcategory_id == 72
            assert not result.classification_incomplete

    asyncio.run(run())
    assert [(provider, payload["model"]) for provider, payload in observed_requests] == [
        (image["provider"], image["model"]), (selected["provider"], selected["model"]),
    ]
    if selected["provider"] == "anthropic":
        schema = observed_requests[-1][1]["output_config"]["format"]["schema"]
        if strategy == "split_choice":
            choices = schema["$defs"]["EnumClassification"]["properties"]["subcategory_id"]["anyOf"]
            assert choices == [{"enum": sorted(SUBCATEGORY_IDS), "type": "integer"}, {"type": "null"}]
        else:
            assert "EnumClassification" not in schema["$defs"]


@pytest.mark.parametrize(("value", "expected"), [(None, None), (72, 72), (999999, "invalid"), ("72", "invalid")])
def test_enum_validation_enforces_choices_locally(value, expected):
    def respond(request):
        payload = json.loads(request.content)
        assert payload["output_config"]["format"]["schema"]["additionalProperties"] is False
        return Response(200, json={
            "stop_reason": "end_turn", "content": [{"type": "text", "text": json.dumps({
                "classifications": [{"line_id": 0, "subcategory_id": value}],
            })}],
        })

    async def classify():
        async with AsyncClient(transport=MockTransport(respond), base_url=BASE_URL) as client:
            return await AnthropicSession(client).choice_classifier(SONNET["model"]).classify(
                [{"line_id": 0, "normalized_name": "Leche"}])

    if expected == "invalid":
        with pytest.raises(ReceiptExtractionError, match="outside the receipt schema"):
            asyncio.run(classify())
    else:
        assert asyncio.run(classify())[0].subcategory_id == expected


@pytest.mark.parametrize("stop_reason", ["max_tokens", "refusal"])
def test_claude_handles_truncation_and_refusal(stop_reason):
    async def run():
        def respond(request):
            return Response(200, json={"stop_reason": stop_reason, "content": [{"type": "text", "text": "hidden"}]})
        async with AsyncClient(transport=MockTransport(respond), base_url=BASE_URL) as client:
            await ClaudeMessages(client, HAIKU["model"]).extract(b"image", "image/png")

    with pytest.raises(ReceiptExtractionError, match="did not complete"):
        asyncio.run(run())


def test_constraints_unsupported_by_claude_are_still_enforced_and_images_stay_original():
    async def run():
        def respond(request):
            schema = json.loads(request.content)["output_config"]["format"]["schema"]
            item = schema["$defs"]["ExtractedProduct"]["properties"]
            assert "minimum" not in item["quantity"]["anyOf"][0]
            assert "minimum: 1." in item["quantity"]["anyOf"][0]["description"]
            return Response(200, json={"stop_reason": "end_turn", "content": [{"type": "text", "text": json.dumps({
                "purchase_date": None, "purchase_location": None,
                "items": [{"normalized_name": "Leche", "quantity": 0, "weight_kg": None, "line_total": 1.10}],
            })}]})
        async with AsyncClient(transport=MockTransport(respond), base_url=BASE_URL) as client:
            extractor = ClaudeMessages(client, HAIKU["model"])
            with pytest.raises(ReceiptExtractionError, match="base64 image size limit"):
                await extractor.extract(bytes(7_500_001), "image/png")
            with pytest.raises(ReceiptExtractionError, match="outside the receipt schema"):
                await extractor.extract(b"image", "image/png")

    asyncio.run(run())
