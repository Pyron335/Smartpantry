"""Exercise the OpenAI API adapters over an in-process HTTP transport."""

import asyncio
from functools import partial
import json

from fastapi.testclient import TestClient
from httpx2 import AsyncClient, MockTransport, ReadTimeout, Response
from PIL import Image
import pytest

from ai.contracts import ReceiptExtractionError
from ai.providers.openai import OpenAIProvider
from ai.providers.openai import client as openai_client
from ai.providers.openai.decisions import OpenAIDecisionClassifier
from ai_settings import AIProfile
from app import app


def test_native_decisions_keeps_valid_answers_and_marks_refusals_partial(monkeypatch, tmp_path):
    profile = AIProfile.model_validate({
        "strategy": "split_choice",
        "image": {"provider": "openai", "model": "gpt-5.4-mini-2026-03-17"},
        "classification": {"provider": "openai", "model": "gpt-6-luna"},
    })
    monkeypatch.setenv("SMARTPRINT_AI_PROFILE", profile.model_dump_json())
    monkeypatch.setenv("OPENAI_API_KEY", "unit-test-only")
    monkeypatch.setenv("SMARTPRINT_DATABASE_PATH", str(tmp_path / "purchases.sqlite3"))
    calls = []

    def provider(request):
        assert request.url.host == "api.openai.com"
        assert request.headers["authorization"] == "Bearer unit-test-only"
        payload = json.loads(request.content)
        calls.append(request.url.path)
        if request.url.path == "/v1/responses":
            assert payload["store"] is False
            items = [{"normalized_name": name, "quantity": 1, "weight_kg": None, "line_total": 1.0}
                     for name in ("Leche", "Queso", None, "Vaso")]
            ticket = json.dumps({"purchase_date": None, "purchase_location": "Tienda", "items": items})
            return Response(200, json={
                "status": "completed", "output": [
                    {"type": "reasoning", "summary": []},
                    {"type": "message", "content": [{"type": "output_text", "text": ticket}]},
                ],
            })
        assert request.url.path == "/v1/decisions" and payload["model"] == "gpt-6-luna"
        assert [q["name"] for q in payload["questions"]] == ["line_0", "line_1", "line_3"]
        assert {q["type"] for q in payload["questions"]} == {"choice"}
        assert "unknown" in {choice["value"] for choice in payload["questions"][0]["choices"]}
        return Response(200, json={"answers": [
            {"type": "choice", "name": "line_3", "choice": "unknown"},
            {"type": "choice", "name": "line_0", "choice": "72"},
            {"type": "refusal", "name": "line_1"},
        ]})

    monkeypatch.setattr(openai_client, "AsyncClient", partial(AsyncClient, transport=MockTransport(provider)))
    photo = tmp_path / "ticket.png"
    Image.new("RGB", (30, 20), "white").save(photo)
    with TestClient(app) as service:
        response = service.post("/api/photos", content=photo.read_bytes(), headers={"Content-Type": "image/png"})
    assert response.status_code == 200
    assert response.json()["classification_incomplete"] is True
    assert [item["subcategory_id"] for item in response.json()["extraction"]["items"]] == [72, None, None, None]
    assert calls == ["/v1/responses", "/v1/decisions"]


@pytest.mark.parametrize(("response", "message"), [
    (lambda request: Response(401, text="secret upstream body"), "HTTP 401"),
    (lambda request: Response(200, json={"status": "incomplete", "output": []}),
     "did not complete"),
    (lambda request: Response(200, json={"status": "completed", "output": [
        {"type": "message", "content": [{"type": "refusal", "refusal": "secret upstream body"}]},
    ]}), "declined"),
    (lambda request: Response(200, json={"status": "completed", "output": [
        {"type": "message", "content": [{"type": "output_text", "text": "{invalid JSON"}]},
    ]}), "outside the receipt schema"),
])
def test_responses_does_not_expose_provider_body(response, message):
    from ai.providers.openai.responses import OpenAIResponses

    async def request():
        async with AsyncClient(transport=MockTransport(response), base_url="https://api.openai.com/v1/") as client:
            return await OpenAIResponses(client, "gpt-5.4-mini").extract(b"image", "image/png")

    with pytest.raises(ReceiptExtractionError, match=message) as result:
        asyncio.run(request())
    assert "secret upstream body" not in str(result.value)


def test_decisions_validates_limits_before_sending_and_maps_timeout():
    def timeout(request):
        raise ReadTimeout("internal", request=request)

    async def run():
        with pytest.raises(ValueError, match="requires gpt-6-luna"):
            OpenAIProvider().validate("choice_classification", "gpt-5.4-mini")
        async with AsyncClient(transport=MockTransport(timeout), base_url="https://api.openai.com/v1/") as client:
            classifier = OpenAIDecisionClassifier(client, "gpt-6-luna")
            with pytest.raises(ReceiptExtractionError, match="question or option limit"):
                await classifier.classify([{"line_id": i, "normalized_name": "Leche"} for i in range(401)])
            with pytest.raises(TimeoutError, match="OpenAI request timed out"):
                await classifier.classify([{"line_id": 0, "normalized_name": "Leche"}])

    asyncio.run(run())
