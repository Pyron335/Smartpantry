"""Exercise the upload API with a simulated Gemini HTTP service."""

import json
import os
from base64 import b64decode
from contextlib import contextmanager
from functools import partial
from io import BytesIO
from unittest import TestCase
from unittest.mock import patch

from fastapi.testclient import TestClient
from httpx2 import AsyncClient, MockTransport, ReadTimeout, Response
from PIL import Image

from app import app


class ExtractionTests(TestCase):
    """Verify provider isolation, request format, and response validation."""

    def setUp(self):
        """Create a valid PNG entirely in memory for each test."""
        with BytesIO() as buffer:
            Image.new("RGB", (18, 30)).save(buffer, "PNG")
            self.photo = buffer.getvalue()

    @contextmanager
    def gemini_app(self, handler):
        """Yield the app with Gemini enabled and HTTP handled by ``handler``."""
        settings = {
            "SMARTPRINT_AI_PROVIDER": "gemini",
            "SMARTPRINT_GEMINI_MODEL": "gemini-3.1-flash-lite",
            "GEMINI_API_KEY": "test-key",
        }
        mock_client = partial(AsyncClient, transport=MockTransport(handler))
        with patch.dict(os.environ, settings), patch("ai.gemini.AsyncClient", mock_client):
            with TestClient(app) as client:
                yield client

    def test_extracts_validated_ticket_from_an_inline_photo(self):
        """The request includes the image and the response keeps each purchased item line."""
        ticket = {
            "items": [
                {"name": "Example item", "unit_price": 14.99, "purchase_location": "Papelería Norte", "quantity": 2},
                {"name": "Second item", "unit_price": 0, "purchase_location": "Papelería Norte", "quantity": 1},
            ],
        }

        def verify_request(request):
            """Check the outgoing request and return a completed model response."""
            payload = json.loads(request.content)
            self.assertEqual(request.url.path, "/v1beta/interactions")
            self.assertEqual(request.headers["x-goog-api-key"], "test-key")
            self.assertEqual(payload["model"], "gemini-3.1-flash-lite")
            self.assertIs(payload["store"], False)
            self.assertEqual(payload["input"][0]["mime_type"], "image/png")
            self.assertEqual(b64decode(payload["input"][0]["data"]), self.photo)
            schema = payload["response_format"]["schema"]
            self.assertEqual(set(schema["required"]), set(ticket))
            self.assertEqual(schema["properties"]["items"]["type"], "array")
            self.assertEqual(set(schema["$defs"]["ReceiptItem"]["required"]), set(ticket["items"][0]))
            return Response(200, json={
                "status": "completed",
                "steps": [{"type": "model_output", "content": [{"type": "text", "text": json.dumps(ticket)}]}],
            })

        with self.gemini_app(verify_request) as client:
            response = client.post("/api/photos", content=self.photo, headers={"Content-Type": "image/png"})

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["extraction"], ticket)

    def test_invalid_photo_never_reaches_provider(self):
        """Reject corrupt bytes before the adapter can send them externally."""
        def reject_request(request):
            """Fail if an outbound request is attempted."""
            self.fail("An invalid photo reached the provider.")

        with self.gemini_app(reject_request) as client:
            response = client.post("/api/photos", content=b"broken", headers={"Content-Type": "image/png"})

        self.assertEqual(response.status_code, 422)

    def test_invalid_model_output_returns_bad_gateway(self):
        """Reject a price expressed as a JSON string inside a purchased item."""
        invalid_ticket = {
            "items": [
                {"name": "Example item", "unit_price": "14.99", "purchase_location": None, "quantity": 2},
            ],
        }
        response_body = {
            "status": "completed",
            "steps": [{"type": "model_output", "content": [{"type": "text", "text": json.dumps(invalid_ticket)}]}],
        }
        with self.gemini_app(lambda request: Response(200, json=response_body)) as client:
            response = client.post("/api/photos", content=self.photo, headers={"Content-Type": "image/png"})

        self.assertEqual(response.status_code, 502)

    def test_provider_timeout_returns_gateway_timeout(self):
        """Translate the transport timeout to an HTTP 504 response."""
        def time_out(request):
            """Simulate a timeout from the remote HTTP transport."""
            raise ReadTimeout("Mock provider timeout", request=request)

        with self.gemini_app(time_out) as client:
            response = client.post("/api/photos", content=self.photo, headers={"Content-Type": "image/png"})

        self.assertEqual(response.status_code, 504)

    def test_validation_only_mode_preserves_upload_response(self):
        """Keep the existing metadata contract when extraction is disabled."""
        with patch.dict(os.environ, {"SMARTPRINT_AI_PROVIDER": "none"}), TestClient(app) as client:
            response = client.post("/api/photos", content=self.photo, headers={"Content-Type": "image/png"})

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {
            "media_type": "image/png", "size_bytes": len(self.photo), "width": 18, "height": 30,
        })
