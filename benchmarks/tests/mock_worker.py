"""Start the real architecture with in-process mocks for the configured providers."""

from functools import partial
import json
from pathlib import Path
import sys

from httpx2 import AsyncClient, MockTransport, Response
import uvicorn

if __name__ == "__main__":
    sys.path.insert(0, str(Path.cwd() / "Backend"))
from ai.providers.anthropic import client as anthropic_client
from ai.providers.google import gemini
from ai.providers.openai import client as openai_client


def provider(request):
    """Return consistent mock receipts and require the expected provider modalities."""
    payload = json.loads(request.content)
    if request.url.path.endswith("/decisions"):
        assert isinstance(payload["input"], str)
        return Response(200, json={"answers": {key: {"type": "choice", "choice": "72"} for key in payload["questions"]},
                                   "usage": {"total_input_tokens": 640, "total_output_tokens": 0}})
    schema = payload["response_format"]["schema"]
    if "classifications" in schema["properties"]:
        assert isinstance(payload["input"], str)
        output = {"classifications": [{"line_id": 0, "subcategory_id": 72}]}
    else:
        assert len([part for part in payload["input"] if part["type"] == "image"]) == 1
        item = {"normalized_name": "Leche", "quantity": 1, "weight_kg": None, "line_total": 1.10}
        if "ReceiptItem" in schema["$defs"]:
            item["subcategory_id"] = 72
        output = {"purchase_date": "2026-12-01", "purchase_location": "Mercado de prueba", "items": [item]}
    return Response(200, json={"status": "completed", "model": payload["model"],
                               "steps": [{"type": "model_output", "content": [{"type": "text", "text": json.dumps(output)}]}],
                               "usage": {"total_input_tokens": 280, "total_output_tokens": 40,
                                         "total_cached_tokens": 0, "total_thought_tokens": 5}})


def openai_provider(request):
    """Simulate the documented Responses and Decisions wire formats."""
    assert request.headers["authorization"] == "Bearer mock-openai-only"
    payload = json.loads(request.content)
    usage = {"input_tokens": 640, "output_tokens": 0, "input_tokens_details": {"cached_tokens": 0, "cache_write_tokens": 0},
             "output_tokens_details": {"reasoning_tokens": 0}}
    if request.url.path == "/v1/decisions":
        assert payload["model"] == "gpt-6-luna"
        assert isinstance(payload["input"], str) and payload["questions"][0]["type"] == "choice"
        assert {"value": "72", "description": "Huevos, leche y mantequilla / Leche y bebidas vegetales"} in payload["questions"][0]["choices"]
        answers = [{"type": "choice", "name": item["name"], "choice": "72"} for item in payload["questions"]]
        return Response(200, json={"answers": answers, "model": payload["model"], "usage": usage})

    assert request.url.path == "/v1/responses" and payload["store"] is False
    schema = payload["text"]["format"]["schema"]
    if "classifications" in schema["properties"]:
        assert isinstance(payload["input"], str)
        output = {"classifications": [{"line_id": 0, "subcategory_id": 72}]}
    else:
        content = payload["input"][0]["content"]
        assert sum(part["type"] == "input_image" for part in content) == 1
        item = {"normalized_name": "Leche", "quantity": 1, "weight_kg": None, "line_total": 1.10}
        if "ReceiptItem" in schema["$defs"]:
            item["subcategory_id"] = 72
        output = {"purchase_date": "2026-12-01", "purchase_location": "Mercado de prueba", "items": [item]}
    usage["output_tokens"] = 40
    return Response(200, json={"status": "completed", "model": payload["model"], "usage": usage, "output": [
        {"type": "message", "role": "assistant", "status": "completed",
         "content": [{"type": "output_text", "text": json.dumps(output)}]},
    ]})



def anthropic_provider(request):
    """Simulate Claude Messages for both models and all structured output schemas."""
    assert request.url.host == "api.anthropic.com" and request.url.path == "/v1/messages"
    assert request.headers["authorization"] == "Bearer mock-anthropic-only"
    assert request.headers["anthropic-version"] == "2026-10-21"
    payload = json.loads(request.content)
    assert payload["model"] in {"claude-haiku-5-5", "claude-sonnet-5-5"}
    assert payload["max_tokens"] > 0
    assert len(payload["messages"]) == 1
    assert payload["output_config"]["format"]["type"] == "json_schema"
    schema = payload["output_config"]["format"]["schema"]
    content = payload["messages"][0]["content"]
    if "classifications" in schema["properties"]:
        assert isinstance(content, str)
        assert json.loads(content)["products"] == [{"line_id": 0, "normalized_name": "Leche"}]
        output = {"classifications": [{"line_id": 0, "subcategory_id": 72}]}
    else:
        assert sum(part["type"] == "image" and part["source"]["type"] == "base64" for part in content) == 1
        item = {"normalized_name": "Leche", "quantity": 1, "weight_kg": None, "line_total": 1.10}
        if "ReceiptItem" in schema["$defs"]:
            item["subcategory_id"] = 72
        output = {"purchase_date": "2026-12-01", "purchase_location": "Mercado de prueba", "items": [item]}
    return Response(200, json={
        "model": payload["model"], "stop_reason": "end_turn",
        "content": [{"type": "thinking", "thinking": ""}, {"type": "text", "text": json.dumps(output)}],
        "usage": {"input_tokens": 500, "cache_read_input_tokens": 80, "cache_creation_input_tokens": 20,
                  "cache_creation": {"ephemeral_5m_input_tokens": 20, "ephemeral_1h_input_tokens": 0},
                  "output_tokens": 40, "output_tokens_details": {"thinking_tokens": 5}},
    })


if __name__ == "__main__":
    gemini.AsyncClient = partial(AsyncClient, transport=MockTransport(provider))
    openai_client.AsyncClient = partial(AsyncClient, transport=MockTransport(openai_provider))
    anthropic_client.AsyncClient = partial(AsyncClient, transport=MockTransport(anthropic_provider))
    uvicorn.run("app:app", host="127.0.0.1", port=int(sys.argv[1]), log_level="warning")
