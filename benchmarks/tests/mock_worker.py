"""Start the real architecture with an in-process mock for Google's API only."""

from functools import partial
import json
from pathlib import Path
import sys

from httpx2 import AsyncClient, MockTransport, Response
import uvicorn

sys.path.insert(0, str(Path.cwd() / "Backend"))
from ai.providers.google import gemini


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


gemini.AsyncClient = partial(AsyncClient, transport=MockTransport(provider))
uvicorn.run("app:app", host="127.0.0.1", port=int(sys.argv[1]), log_level="warning")
