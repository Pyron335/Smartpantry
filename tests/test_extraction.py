"""Exercise the upload API with a simulated Gemini HTTP service."""

import json
import os
import sqlite3
from asyncio import run
from base64 import b64decode
from contextlib import closing, contextmanager, redirect_stdout
from functools import partial
from io import BytesIO, StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from fastapi.testclient import TestClient
from httpx2 import AsyncClient, ConnectError, MockTransport, ReadTimeout, Response
from PIL import Image

from ai.contracts import Ticket
from ai.providers.google.config import DEFAULT_VARIANT
from app import app
from catalog import CATEGORIES
from database import initialize_database, save_receipt
from run_gemini import diagnose_gemini


def gemini_response(output):
    return Response(200, json={
        "status": "completed",
        "steps": [{"type": "model_output", "content": [{"type": "text", "text": json.dumps(output)}]}],
    })


class ExtractionTests(TestCase):
    """Verify provider isolation, request format, and response validation."""

    def setUp(self):
        """Create a synthetic ticket, a photo, and an isolated local database path."""
        with BytesIO() as buffer:
            Image.new("RGB", (18, 30)).save(buffer, "PNG")
            self.photo = buffer.getvalue()
        directory = self.enterContext(TemporaryDirectory())
        self.database_path = Path(directory) / "test.sqlite3"
        self.enterContext(patch.dict(os.environ, {"SMARTPRINT_DATABASE_PATH": str(self.database_path)}))
        self.ticket = {
            "purchase_date": "2026-11-28",
            "purchase_location": "Supermercado de ejemplo",
            "items": [
                {
                    "normalized_name": "Leche semidesnatada",
                    "subcategory_id": 72, "quantity": 2, "weight_kg": None,
                    "line_total": 1.90,
                },
                {
                    "normalized_name": "Manzana Golden",
                    "subcategory_id": 27, "quantity": None, "weight_kg": 0.8,
                    "line_total": 1.20,
                },
            ],
        }
        self.extracted_ticket = self.ticket | {"items": [
            {key: value for key, value in item.items() if key != "subcategory_id"}
            for item in self.ticket["items"]
        ]}

    @contextmanager
    def gemini_app(self, handler, **overrides):
        """Yield the app with Gemini enabled and HTTP handled by ``handler``."""
        settings = {
            "SMARTPRINT_AI_PROVIDER": "gemini",
            "SMARTPRINT_GEMINI_VARIANT": "flash-two-calls",
            "SMARTPRINT_GEMINI_MODEL": "legacy-extraction-model",
            "SMARTPRINT_GEMINI_EXTRACTION_MODEL": "visual-test-model",
            "SMARTPRINT_GEMINI_CLASSIFICATION_MODEL": "text-test-model",
            "GEMINI_API_KEY": "test-key",
        }
        settings.update(overrides)
        mock_client = partial(AsyncClient, transport=MockTransport(handler))
        with patch.dict(os.environ, settings), patch("ai.providers.google.gemini.AsyncClient", mock_client):
            with TestClient(app) as client:
                yield client

    def test_extracts_validated_ticket_from_an_inline_photo(self):
        """Save validated lines in order with their exact euro values and catalog links."""
        calls = []

        def verify_request(request):
            """Check the outgoing request and return a completed model response."""
            payload = json.loads(request.content)
            self.assertEqual(request.url.path, "/v1beta/interactions")
            self.assertEqual(request.headers["x-goog-api-key"], "test-key")
            self.assertIs(payload["store"], False)
            self.assertNotIn("previous_interaction_id", payload)
            calls.append(payload["model"])
            schema = payload["response_format"]["schema"]
            if payload["model"] == "text-test-model":
                self.assertEqual(json.loads(payload["input"]), {"products": [
                    {"line_id": 0, "normalized_name": "Leche semidesnatada"},
                    {"line_id": 1, "normalized_name": "Manzana Golden"},
                ]})
                self.assertEqual(json.loads(payload["system_instruction"].split("Taxonomy:\n", 1)[1]), CATEGORIES)
                self.assertEqual(set(schema["$defs"]["Classification"]["required"]), {"line_id", "subcategory_id"})
                return gemini_response({"classifications": [
                    {"line_id": 1, "subcategory_id": 27},
                    {"line_id": 0, "subcategory_id": 72},
                ]})

            self.assertEqual(payload["model"], "visual-test-model")
            instruction, image = payload["input"]
            self.assertEqual(instruction["type"], "text")
            self.assertEqual(image["type"], "image")
            self.assertEqual(image["mime_type"], "image/png")
            self.assertEqual(b64decode(image["data"]), self.photo)
            self.assertNotIn("Taxonomy:", payload["system_instruction"])
            self.assertNotIn("Leche y bebidas vegetales", payload["system_instruction"])
            self.assertEqual(set(schema["required"]), set(self.extracted_ticket))
            self.assertEqual(schema["properties"]["items"]["type"], "array")
            item_schema = schema["$defs"]["ExtractedProduct"]
            self.assertEqual(set(item_schema["required"]), set(self.extracted_ticket["items"][0]))
            self.assertEqual(item_schema["properties"]["line_total"]["type"], ["number", "null"])
            weight = item_schema["properties"]["weight_kg"]
            self.assertEqual(weight["type"], ["number", "null"])
            self.assertEqual(weight["minimum"], 0)
            self.assertNotIn("gt", weight)
            self.assertNotIn("price_per_kg", payload["system_instruction"])
            self.assertTrue(
                {"name", "original_name", "subcategory_id", "line_id", "unit_price", "price_per_kg", "needs_review"}
                .isdisjoint(item_schema["properties"])
            )
            unit_item, weighted_item = self.extracted_ticket["items"]
            return gemini_response(self.extracted_ticket | {"items": [
                unit_item, weighted_item | {"quantity": 1},
            ]})

        with self.gemini_app(verify_request) as client:
            self.assertEqual(client.get("/api/status").json(), {"extraction_enabled": True})
            response = client.post("/api/photos", content=self.photo, headers={"Content-Type": "image/png"})
            catalog = client.get("/api/categories").json()

        initialize_database(self.database_path)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(calls, ["visual-test-model", "text-test-model"])
        self.assertNotIn("classification_incomplete", response.json())
        expected = self.ticket | {"items": [
            item | {
                "unit_price": price,
                "price_per_kg": price if item["weight_kg"] is not None else None,
                "needs_review": False,
                "review_reasons": [],
            }
            for item, price in zip(self.ticket["items"], [0.95, 1.50], strict=True)
        ]}
        self.assertEqual(response.json()["extraction"], expected)
        self.assertEqual(len(catalog), 26)
        with closing(sqlite3.connect(self.database_path)) as database:
            columns = {column[1] for column in database.execute("PRAGMA table_info(receipt_items)")}
            self.assertIn("normalized_name", columns)
            self.assertNotIn("name", columns)
            rows = database.execute(
                """SELECT r.purchase_date, r.purchase_location, i.line_number, i.normalized_name,
                          i.unit_price, i.line_total, i.quantity, i.weight_kg, c.name, s.name
                   FROM receipts AS r
                   JOIN receipt_items AS i ON i.receipt_id = r.id
                   JOIN subcategories AS s ON s.id = i.subcategory_id
                   JOIN categories AS c ON c.id = s.category_id
                   WHERE r.id = ? ORDER BY i.line_number""",
                (response.json()["receipt_id"],),
            ).fetchall()
            self.assertEqual(database.execute("SELECT COUNT(*) FROM subcategories").fetchone()[0], 152)
        self.assertEqual(rows, [
            ("2026-11-28", "Supermercado de ejemplo", 1, "Leche semidesnatada", "0.95", "1.9", 2, None,
             "Huevos, leche y mantequilla", "Leche y bebidas vegetales"),
            ("2026-11-28", "Supermercado de ejemplo", 2, "Manzana Golden", "1.5", "1.2", None, "0.8",
             "Fruta y verdura", "Fruta"),
        ])

    def test_gemini_variants_use_the_expected_models_and_endpoints(self):
        """Exercise the normal upload route with each variant and the branch default."""
        expected = {
            "flash-single": [("/v1beta/interactions", "visual-test-model")],
            "flash-two-calls": [("/v1beta/interactions", "visual-test-model"),
                                ("/v1beta/interactions", "text-test-model")],
            "flash-decision": [("/v1beta/interactions", "visual-test-model"),
                               ("/v1beta/decisions", "gemini-decision-1")],
        }

        for setting in ("", *expected):
            variant = setting or DEFAULT_VARIANT
            with self.subTest(setting=setting, variant=variant):
                calls = []

                def verify_request(request):
                    payload = json.loads(request.content)
                    endpoint = request.url.path
                    calls.append((endpoint, payload["model"]))
                    if endpoint == "/v1beta/decisions":
                        self.assertEqual(list(payload["questions"]), ["0", "1"])
                        choices = payload["questions"]["0"]["criteria"]
                        self.assertEqual(len(choices), 153)
                        self.assertIn("72", choices)
                        self.assertIn("unknown", choices)
                        self.assertEqual(json.loads(payload["input"])["products"][1]["normalized_name"], "Manzana Golden")
                        return Response(200, json={"answers": {
                            "1": {"type": "choice", "choice": "27"},
                            "0": {"type": "choice", "choice": "72"},
                        }})
                    schema = payload["response_format"]["schema"]
                    if "ReceiptItem" in schema["$defs"]:
                        self.assertIn("subcategory_id", schema["$defs"]["ReceiptItem"]["required"])
                        self.assertNotIn("unit_price", schema["$defs"]["ReceiptItem"]["properties"])
                        return gemini_response(self.ticket)
                    if "Classification" in schema["$defs"]:
                        return gemini_response({"classifications": [
                            {"line_id": 0, "subcategory_id": 72}, {"line_id": 1, "subcategory_id": 27},
                        ]})
                    return gemini_response(self.extracted_ticket)

                with self.gemini_app(verify_request, SMARTPRINT_GEMINI_VARIANT=setting) as client:
                    response = client.post("/api/photos", content=self.photo, headers={"Content-Type": "image/png"})
                self.assertEqual(response.status_code, 200)
                self.assertEqual(calls, expected[variant])
                self.assertEqual([item["subcategory_id"] for item in response.json()["extraction"]["items"]], [72, 27])
                self.assertNotIn("classification_incomplete", response.json())

    def test_decision_missing_answer_preserves_partial_classifications(self):
        """Keep the extracted lines when Decisions omits one of its answers."""
        def verify_request(request):
            if request.url.path.endswith("/decisions"):
                return Response(200, json={"answers": {"1": {"type": "choice", "choice": "27"}}})
            return gemini_response(self.extracted_ticket)

        with self.gemini_app(verify_request, SMARTPRINT_GEMINI_VARIANT="flash-decision") as client:
            response = client.post("/api/photos", content=self.photo, headers={"Content-Type": "image/png"})
        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.json()["classification_incomplete"])
        self.assertEqual([item["subcategory_id"] for item in response.json()["extraction"]["items"]], [None, 27])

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
        self.extracted_ticket["items"][0]["line_total"] = "1.90"

        def malformed_extraction(request):
            self.assertEqual(json.loads(request.content)["model"], "visual-test-model")
            return gemini_response(self.extracted_ticket)

        with self.gemini_app(malformed_extraction) as client:
            response = client.post("/api/photos", content=self.photo, headers={"Content-Type": "image/png"})

        self.assertEqual(response.status_code, 502)
        self.assertIn("no pudo validar", response.json()["detail"])
        with closing(sqlite3.connect(self.database_path)) as database:
            self.assertEqual(database.execute("SELECT COUNT(*) FROM receipts").fetchone()[0], 0)

    def test_bad_request_distinguishes_gemini_errors_without_echoing_provider_text(self):
        private_text = "PRIVATE_PROVIDER_TEXT"
        cases = [
            (
                {"code": 400, "status": "INVALID_ARGUMENT", "details": [{"reason": "API_KEY_INVALID"}]},
                "rechazó la clave API", "api_key_invalid",
            ),
            ({"code": "failed_precondition"}, "configuración del proyecto", "failed_precondition"),
            ({"code": "invalid_request", "message": f"Unknown keyword in schema: {private_text}"},
             "esquema de extracción", "response_schema"),
            ({"code": private_text}, "solicitud de extracción", None),
        ]
        for error, detail, reason in cases:
            with self.subTest(reason=reason):
                provider_error = {"message": private_text} | error

                def reject_request(request):
                    return Response(400, json={"error": provider_error})

                with self.gemini_app(reject_request) as client, self.assertLogs("app", level="WARNING") as logs:
                    response = client.post("/api/photos", content=self.photo, headers={"Content-Type": "image/png"})

                self.assertEqual(response.status_code, 502)
                self.assertIn(detail, response.json()["detail"])
                self.assertNotIn(private_text, response.text)
                self.assertNotIn(private_text, "\n".join(logs.output))
                if reason:
                    self.assertIn(reason, "\n".join(logs.output))

    def test_zero_weight_is_rejected_by_local_validation(self):
        item = self.extracted_ticket["items"][1] | {"weight_kg": 0}
        with self.gemini_app(lambda request: gemini_response(self.extracted_ticket | {"items": [item]})) as client:
            response = client.post("/api/photos", content=self.photo, headers={"Content-Type": "image/png"})

        self.assertEqual(response.status_code, 502)
        self.assertIn("no pudo validar", response.json()["detail"])

    def test_diagnostic_checks_access_and_extracts_a_synthetic_image_without_saving(self):
        requests = []

        def verify_diagnostic(request):
            requests.append(request.method)
            self.assertEqual(request.headers["x-goog-api-key"], "test-key")
            if request.method == "GET":
                self.assertEqual(request.url.path, "/v1beta/models/visual-test-model")
                return Response(200, json={"name": "models/visual-test-model"})

            payload = json.loads(request.content)
            self.assertEqual(payload["model"], "visual-test-model")
            image = payload["input"][1]
            with Image.open(BytesIO(b64decode(image["data"]))) as decoded:
                self.assertEqual(decoded.size, (320, 480))
            return Response(400, json={
                "error": {"code": "invalid_request", "message": "Unsupported request parameter. test-key"},
            })

        mock_client = partial(AsyncClient, transport=MockTransport(verify_diagnostic))
        with patch.dict(os.environ, {"SMARTPRINT_GEMINI_EXTRACTION_MODEL": "visual-test-model"}):
            with patch("ai.providers.google.gemini.AsyncClient", mock_client), redirect_stdout(StringIO()) as output:
                self.assertFalse(run(diagnose_gemini("test-key")))

        self.assertEqual(requests, ["GET", "POST"])
        self.assertIn("Unsupported request parameter.", output.getvalue())
        self.assertNotIn("test-key", output.getvalue())
        self.assertFalse(self.database_path.exists())

    def test_unknown_subcategory_is_saved_for_review(self):
        """Discard an unrecognized category ID without losing the purchased item."""
        def classify(request):
            if json.loads(request.content)["model"] == "visual-test-model":
                return gemini_response(self.extracted_ticket)
            return gemini_response({"classifications": [
                {"line_id": 0, "subcategory_id": 99999},
                {"line_id": 1, "subcategory_id": 27},
            ]})

        with self.gemini_app(classify) as client:
            response = client.post("/api/photos", content=self.photo, headers={"Content-Type": "image/png"})

        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.json()["classification_incomplete"])
        item = response.json()["extraction"]["items"][0]
        self.assertIsNone(item["subcategory_id"])
        self.assertTrue(item["needs_review"])
        self.assertEqual(item["review_reasons"], ["missing_subcategory"])
        with closing(sqlite3.connect(self.database_path)) as database:
            row = database.execute(
                "SELECT subcategory_id, needs_review FROM receipt_items WHERE receipt_id = ? AND line_number = 1",
                (response.json()["receipt_id"],),
            ).fetchone()
        self.assertEqual(row, (None, 1))

    def test_classifier_failures_preserve_extracted_items(self):
        """Persist the draft when the text stage fails or its response is malformed."""
        for failure in ("http", "connection", "timeout", "invalid_json", "invalid_id_type"):
            with self.subTest(failure=failure):
                def handler(request):
                    if json.loads(request.content)["model"] == "visual-test-model":
                        return gemini_response(self.extracted_ticket)
                    match failure:
                        case "http":
                            return Response(503)
                        case "connection":
                            raise ConnectError("Mock connection error", request=request)
                        case "timeout":
                            raise ReadTimeout("Mock timeout", request=request)
                        case "invalid_json":
                            return Response(200, content=b"not a JSON response")
                        case "invalid_id_type":
                            return gemini_response({"classifications": [{"line_id": "0", "subcategory_id": 72}]})

                with self.gemini_app(handler) as client:
                    response = client.post("/api/photos", content=self.photo, headers={"Content-Type": "image/png"})

                self.assertEqual(response.status_code, 200)
                self.assertTrue(response.json()["classification_incomplete"])
                self.assertIsInstance(response.json()["receipt_id"], int)
                items = response.json()["extraction"]["items"]
                self.assertEqual([item["subcategory_id"] for item in items], [None, None])
                self.assertEqual([item["unit_price"] for item in items], [0.95, 1.50])

    def test_empty_extraction_skips_classification_and_storage(self):
        def empty_receipt(request):
            self.assertEqual(json.loads(request.content)["model"], "visual-test-model")
            return gemini_response(self.extracted_ticket | {"items": []})

        with self.gemini_app(empty_receipt) as client:
            response = client.post("/api/photos", content=self.photo, headers={"Content-Type": "image/png"})

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["extraction"]["items"], [])
        self.assertNotIn("receipt_id", response.json())

    def test_legacy_model_setting_only_changes_the_visual_stage(self):
        models = []

        def verify_models(request):
            payload = json.loads(request.content)
            models.append(payload["model"])
            if isinstance(payload["input"], list):
                return gemini_response(self.extracted_ticket)
            return gemini_response({"classifications": [
                {"line_id": 0, "subcategory_id": None},
                {"line_id": 1, "subcategory_id": None},
            ]})

        with self.gemini_app(
            verify_models, SMARTPRINT_GEMINI_EXTRACTION_MODEL="", SMARTPRINT_GEMINI_CLASSIFICATION_MODEL=""
        ) as client:
            response = client.post("/api/photos", content=self.photo, headers={"Content-Type": "image/png"})

        self.assertEqual(response.status_code, 200)
        self.assertEqual(models, ["legacy-extraction-model", "gemini-3.1-flash-lite"])

    def test_derives_unit_price_and_explains_missing_amounts(self):
        first, second = self.ticket["items"]
        first.update(quantity=3, line_total=2)
        second.update(line_total=None)
        ticket = Ticket.model_validate_json(json.dumps(self.ticket), strict=True)
        priced, incomplete = ticket.model_dump(mode="json")["items"]

        self.assertEqual(priced["unit_price"], 0.666667)
        self.assertIsNone(priced["price_per_kg"])
        self.assertFalse(priced["needs_review"])
        self.assertIsNone(incomplete["unit_price"])
        self.assertIsNone(incomplete["price_per_kg"])
        self.assertEqual(incomplete["review_reasons"], ["missing_line_total"])

    def test_rounds_price_per_kg_to_two_decimal_places(self):
        self.ticket["items"][1]["line_total"] = 1.02
        ticket = Ticket.model_validate_json(json.dumps(self.ticket), strict=True)
        weighted = ticket.model_dump(mode="json")["items"][1]

        self.assertEqual(weighted["price_per_kg"], 1.28)
        self.assertEqual(weighted["unit_price"], 1.28)

    def test_saves_a_line_without_quantity_or_weight_without_review(self):
        item = self.extracted_ticket["items"][0] | {"quantity": None, "weight_kg": None}

        def handler(request):
            if json.loads(request.content)["model"] == "visual-test-model":
                return gemini_response(self.extracted_ticket | {"items": [item]})
            return gemini_response({"classifications": [{"line_id": 0, "subcategory_id": 72}]})

        with self.gemini_app(handler) as client:
            response = client.post("/api/photos", content=self.photo, headers={"Content-Type": "image/png"})
            history = client.get("/api/products")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(history.status_code, 200)
        for line in (response.json()["extraction"]["items"][0], history.json()[0]):
            self.assertIsNone(line["quantity"])
            self.assertIsNone(line["weight_kg"])
            self.assertIsNone(line["unit_price"])
            self.assertEqual(line["line_total"], 1.90)
            self.assertFalse(line["needs_review"])
            self.assertEqual(line["review_reasons"], [])

    def test_calculates_prices_even_if_database_contains_a_legacy_printed_rate(self):
        initialize_database(self.database_path)
        save_receipt(self.database_path, Ticket.model_validate_json(json.dumps(self.ticket), strict=True))
        with closing(sqlite3.connect(self.database_path)) as database, database:
            database.execute("ALTER TABLE receipt_items ADD COLUMN price_per_kg TEXT")
            database.execute("UPDATE receipt_items SET price_per_kg = '1.49' WHERE weight_kg IS NOT NULL")

        with patch.dict(os.environ, {"SMARTPRINT_AI_PROVIDER": "none"}), TestClient(app) as client:
            response = client.get("/api/products")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(len(response.json()), 2)
        self.assertEqual(response.json()[1]["price_per_kg"], 1.50)
        self.assertEqual(response.json()[1]["unit_price"], 1.50)

    def test_receipt_write_rolls_back_if_a_line_violates_a_foreign_key(self):
        """A failing second line rolls back the header and the first line."""
        initialize_database(self.database_path)
        ticket = Ticket.model_validate_json(json.dumps(self.ticket), strict=True)
        ticket.items[1].subcategory_id = 99999

        with self.assertRaises(sqlite3.IntegrityError):
            save_receipt(self.database_path, ticket)

        with closing(sqlite3.connect(self.database_path)) as database:
            self.assertEqual(database.execute("SELECT COUNT(*) FROM receipts").fetchone()[0], 0)
            self.assertEqual(database.execute("SELECT COUNT(*) FROM receipt_items").fetchone()[0], 0)

    def test_reads_older_names_and_saves_only_normalized_names(self):
        initialize_database(self.database_path)
        ticket = Ticket.model_validate_json(json.dumps(self.ticket), strict=True)
        older_id = save_receipt(self.database_path, ticket)
        with closing(sqlite3.connect(self.database_path)) as database, database:
            database.execute("ALTER TABLE receipt_items ADD COLUMN name TEXT")
            database.execute(
                "UPDATE receipt_items SET name = 'LECHE SEMI', normalized_name = NULL "
                "WHERE receipt_id = ? AND line_number = 1",
                (older_id,),
            )
            database.execute(
                "UPDATE receipt_items SET name = 'MANZANA GOLDEN' WHERE receipt_id = ? AND line_number = 2",
                (older_id,),
            )

        with patch.dict(os.environ, {"SMARTPRINT_AI_PROVIDER": "none"}), TestClient(app) as client:
            newer_id = save_receipt(self.database_path, ticket)
            products = client.get("/api/products")

        self.assertEqual(products.status_code, 200)
        self.assertEqual([item["name"] for item in products.json()], [
            "Leche semidesnatada", "Manzana Golden", "LECHE SEMI", "Manzana Golden",
        ])
        self.assertEqual(products.json()[2]["review_reasons"], [])
        with closing(sqlite3.connect(self.database_path)) as database:
            rows = database.execute(
                "SELECT name, normalized_name FROM receipt_items WHERE receipt_id = ? ORDER BY line_number",
                (newer_id,),
            ).fetchall()
        self.assertEqual(rows, [(None, "Leche semidesnatada"), (None, "Manzana Golden")])

    def test_deletes_purchase_history_and_keeps_catalog(self):
        ticket = Ticket.model_validate_json(json.dumps(self.ticket), strict=True)
        with patch.dict(os.environ, {"SMARTPRINT_AI_PROVIDER": "none"}), TestClient(app) as client:
            save_receipt(self.database_path, ticket)
            save_receipt(self.database_path, ticket)
            catalog = client.get("/api/categories").json()
            self.assertEqual(len(client.get("/api/products").json()), 4)

            self.assertEqual(client.delete("/api/receipts").status_code, 204)
            self.assertEqual(client.delete("/api/receipts").status_code, 204)
            self.assertEqual(client.get("/api/products").json(), [])
            self.assertEqual(client.get("/api/categories").json(), catalog)

        with closing(sqlite3.connect(self.database_path)) as database:
            self.assertEqual(database.execute("SELECT COUNT(*) FROM receipts").fetchone()[0], 0)
            self.assertEqual(database.execute("SELECT COUNT(*) FROM subcategories").fetchone()[0], 152)

    def test_deletes_individual_purchase_lines(self):
        ticket = Ticket.model_validate_json(json.dumps(self.ticket), strict=True)
        with patch.dict(os.environ, {"SMARTPRINT_AI_PROVIDER": "none"}), TestClient(app) as client:
            receipt_id = save_receipt(self.database_path, ticket)
            first, second = client.get("/api/products").json()
            first_url = f"/api/products/{first['id']}"
            second_url = f"/api/products/{second['id']}"
            self.assertEqual(client.delete(first_url).status_code, 204)
            self.assertEqual(client.get("/api/products").json(), [second])
            with closing(sqlite3.connect(self.database_path)) as database:
                self.assertEqual(database.execute("SELECT id FROM receipts").fetchall(), [(receipt_id,)])

            self.assertEqual(client.delete(second_url).status_code, 204)
            with closing(sqlite3.connect(self.database_path)) as database:
                self.assertEqual(database.execute("SELECT id FROM receipts").fetchall(), [])

            save_receipt(self.database_path, ticket)
            self.assertEqual(client.delete(first_url).status_code, 204)
            self.assertEqual(len(client.get("/api/products").json()), 2)

    def test_migrates_existing_purchase_lines_to_stable_ids(self):
        initialize_database(self.database_path)
        ticket = Ticket.model_validate_json(json.dumps(self.ticket), strict=True)
        save_receipt(self.database_path, ticket)
        with closing(sqlite3.connect(self.database_path)) as database, database:
            database.execute("DROP INDEX receipt_items_item_id")
            database.execute("ALTER TABLE receipt_items DROP COLUMN item_id")

        with patch.dict(os.environ, {"SMARTPRINT_AI_PROVIDER": "none"}), TestClient(app) as client:
            before_restart = client.get("/api/products").json()
        self.assertEqual([item["name"] for item in before_restart], ["Leche semidesnatada", "Manzana Golden"])
        self.assertEqual(len({item["id"] for item in before_restart}), 2)
        self.assertTrue(all(item["id"] for item in before_restart))

        with patch.dict(os.environ, {"SMARTPRINT_AI_PROVIDER": "none"}), TestClient(app) as client:
            self.assertEqual(client.get("/api/products").json(), before_restart)

    def test_failed_history_deletion_rolls_back_purchase_lines(self):
        ticket = Ticket.model_validate_json(json.dumps(self.ticket), strict=True)
        with patch.dict(os.environ, {"SMARTPRINT_AI_PROVIDER": "none"}), TestClient(app) as client:
            save_receipt(self.database_path, ticket)
            with closing(sqlite3.connect(self.database_path)) as database, database:
                database.execute(
                    "CREATE TRIGGER reject_receipt_delete BEFORE DELETE ON receipts "
                    "BEGIN SELECT RAISE(ABORT, 'fixture failure'); END"
                )
            response = client.delete("/api/receipts")
            self.assertEqual(response.status_code, 500)
            self.assertEqual(len(client.get("/api/products").json()), 2)

    def test_lists_saved_products_with_and_without_categories(self):
        """List every stored purchase line even when extraction is disabled."""
        self.ticket["items"][1]["subcategory_id"] = None
        first_ticket = Ticket.model_validate_json(json.dumps(self.ticket), strict=True)
        self.ticket["purchase_date"] = "2026-11-29"
        self.ticket["items"] = self.ticket["items"][:1]
        second_ticket = Ticket.model_validate_json(json.dumps(self.ticket), strict=True)

        with patch.dict(os.environ, {"SMARTPRINT_AI_PROVIDER": "none"}), TestClient(app) as client:
            empty = client.get("/api/products")
            self.assertEqual(empty.status_code, 200)
            self.assertEqual(empty.json(), [])
            save_receipt(self.database_path, first_ticket)
            latest_receipt_id = save_receipt(self.database_path, second_ticket)
            with closing(sqlite3.connect(self.database_path)) as database, database:
                # Legacy rows could contain an AI-generated price or a generic review flag.
                database.execute(
                    "UPDATE receipt_items SET unit_price = '99.99', needs_review = 1 WHERE receipt_id = ?",
                    (latest_receipt_id,),
                )
                database.execute(
                    "UPDATE receipt_items SET quantity = 1, unit_price = '99.99' WHERE weight_kg IS NOT NULL"
                )
            response = client.get("/api/products")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.headers["cache-control"], "no-store")
        latest, earlier, pending = response.json()
        self.assertEqual(latest["purchase_date"], "2026-11-29")
        self.assertEqual(earlier["purchase_date"], "2026-11-28")
        self.assertEqual(latest["name"], "Leche semidesnatada")
        self.assertEqual(latest["category"], "Huevos, leche y mantequilla")
        self.assertEqual(latest["subcategory"], "Leche y bebidas vegetales")
        self.assertEqual(latest["unit_price"], 0.95)
        self.assertEqual(latest["line_total"], 1.90)
        self.assertFalse(latest["needs_review"])
        self.assertEqual(latest["review_reasons"], [])
        self.assertIsNone(pending["category"])
        self.assertIsNone(pending["subcategory"])
        self.assertEqual(pending["weight_kg"], 0.8)
        self.assertIsNone(pending["quantity"])
        self.assertEqual(pending["unit_price"], 1.50)
        self.assertTrue(pending["needs_review"])
        self.assertEqual(pending["review_reasons"], ["missing_subcategory"])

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
            self.assertEqual(client.get("/api/status").json(), {"extraction_enabled": False})
            response = client.post("/api/photos", content=self.photo, headers={"Content-Type": "image/png"})

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {
            "media_type": "image/png", "size_bytes": len(self.photo), "width": 18, "height": 30,
        })
