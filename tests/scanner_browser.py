"""Exercise the browser scanner against a local validation-only FastAPI server."""

import io
import json
import os
from pathlib import Path
import socket
import threading
import time
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from PIL import Image, ImageDraw
from playwright.sync_api import expect, sync_playwright
import uvicorn

from ai.contracts import Ticket
from app import app
from database import save_receipt


ROOT = Path(__file__).resolve().parents[1]
OPENCV = ROOT / "Frontend/static/vendor/opencv-4.12.0.js"
BASE_CORNERS = [(190, 80), (505, 78), (507, 1010), (188, 1008)]
MARKERS = ("#d21d8a", "#00a69e", "#d34b1b", "#1745d2")


def receipt_image(corners, size=(720, 1100), *, clutter=False, shadow=False, wrinkles=False,
                  background="#41434a", backing_sheet=None, format="PNG"):
    image = Image.new("RGB", size, background)
    draw = ImageDraw.Draw(image)
    if backing_sheet:
        draw.rectangle(backing_sheet, fill="#e1dccf")
    if clutter:
        for i in range(0, size[1], 48):
            draw.rectangle((8 + i % 53, i, 100 + i % 59, i + 21), fill="#77918d")
            draw.rectangle((size[0] - 116, i + 12, size[0] - 14, i + 30), fill="#855346")
    tl, tr, br, bl = corners

    def point(x, y):
        return tuple(round((1 - y) * ((1 - x) * tl[i] + x * tr[i]) +
                           y * ((1 - x) * bl[i] + x * br[i])) for i in range(2))

    outline = corners
    if wrinkles:
        outline = [tl, tr, point(.99, .32), point(1, .53), br, bl, point(.01, .67), point(0, .39)]
    draw.polygon(outline, fill="#f3ede0")
    if shadow:
        draw.polygon([point(0, .28), point(1, .37), point(1, .53), point(0, .42)], fill="#aaa294")
        draw.polygon([point(.52, 0), point(.59, 0), point(.78, 1), point(.7, 1)], fill="#fffdf7")
    if wrinkles:
        draw.line([point(.02, .29), point(.33, .36), point(.36, .44)], fill="#bcb5a7", width=4)
    for row in range(2, 95, 4):
        y = row / 100
        draw.line([point(.06, y), point(.53, y)], fill="#242424", width=3)
        draw.line([point(.61, y), point(.70, y)], fill="#242424", width=3)
        draw.line([point(.82, y), point(.95, y)], fill="#242424", width=3)
    # Put distinct markers near all four corners, adjacent to the header and totals.
    for (x, y), color in zip([(.025, .02), (.975, .02), (.975, .98), (.025, .98)], MARKERS):
        draw.polygon([point(x - .013, y - .005), point(x + .013, y - .005),
                      point(x + .013, y + .005), point(x - .013, y + .005)], fill=color)
    return encode(image, format)


def encode(image, format="PNG", **options):
    with io.BytesIO() as buffer:
        image.save(buffer, format, **options)
        return buffer.getvalue()


class ScannerBrowserTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not OPENCV.is_file():
            raise RuntimeError("Install the pinned OpenCV.js build as described in README.md.")
        directory = cls.enterClassContext(TemporaryDirectory())
        cls.database_path = Path(directory) / "scanner.sqlite3"
        cls.enterClassContext(patch.dict(os.environ, {
            "SMARTPRINT_AI_PROVIDER": "none",
            "SMARTPRINT_DATABASE_PATH": str(cls.database_path),
        }))
        listener = cls.enterClassContext(socket.socket())
        listener.bind(("127.0.0.1", 0))
        cls.url = f"http://127.0.0.1:{listener.getsockname()[1]}"
        async def record_upload(scope, receive, send):
            if scope["type"] != "http" or scope["path"] != "/api/photos" or scope["method"] != "POST":
                await app(scope, receive, send)
                return

            body = bytearray()

            async def receive_image():
                message = await receive()
                if message["type"] == "http.request":
                    body.extend(message["body"])
                    if not message.get("more_body"):
                        cls.last_upload = bytes(body)
                return message

            await app(scope, receive_image, send)

        server = uvicorn.Server(uvicorn.Config(record_upload, log_level="error", ws="none"))
        thread = threading.Thread(target=server.run, kwargs={"sockets": [listener]}, daemon=True)
        thread.start()

        def stop_server():
            server.should_exit = True
            thread.join(5)

        cls.addClassCleanup(stop_server)
        for _ in range(100):
            if server.started:
                break
            time.sleep(.025)
        if not server.started:
            raise RuntimeError("Local scanner test server did not start.")
        playwright = cls.enterClassContext(sync_playwright())
        engine = os.getenv("SMARTPRINT_TEST_ENGINE", "chromium")
        cls.browser = getattr(playwright, engine).launch(channel=os.getenv("SMARTPRINT_TEST_BROWSER"))
        cls.addClassCleanup(cls.browser.close)

    def setUp(self):
        context = self.browser.new_context(viewport={"width": 390, "height": 844}, has_touch=True)
        self.addCleanup(context.close)
        self.page = context.new_page()
        self.page.set_default_timeout(12000)
        self.page.add_init_script("""
            window.scannerReports = [];
            const info = console.info;
            console.info = (message, value) => {
              if (message.startsWith?.("SmartPrint scanner")) {
                window.scannerReports.push(structuredClone(value));
              }
              info(message, value);
            };
        """)

    def pick(self, content, mime="image/png"):
        self.page.locator("#photo").set_input_files({"name": "receipt", "mimeType": mime, "buffer": content})

    def preview(self, selector=None):
        if selector:
            self.page.locator(selector).click()
        preview = self.page.locator("#preview")
        expect(preview).to_be_visible()
        self.page.wait_for_function("document.querySelector('#preview').naturalWidth > 0")
        return preview

    def confirm(self):
        with self.page.expect_response(lambda response: response.url.endswith("/api/photos")) as pending:
            self.page.locator("#submit").click()
        response = pending.value
        self.assertTrue(response.ok, response.text())
        self.assertEqual(response.request.headers["content-type"], "image/jpeg")
        expect(self.page.locator("#status")).to_have_text(
            "Ticket recibido y validado. Gemini está desactivado en este servidor."
        )
        return response

    def check_markers(self, data):
        with Image.open(io.BytesIO(data)) as decoded:
            self.assertEqual(decoded.format, "JPEG")
            image = decoded.convert("RGB")
            width, height = image.size
            boxes = [
                (0, 0, width // 4, height // 8),
                (3 * width // 4, 0, width, height // 8),
                (3 * width // 4, 7 * height // 8, width, height),
                (0, 7 * height // 8, width // 4, height),
            ]
            for box, color in zip(boxes, MARKERS):
                target = tuple(bytes.fromhex(color[1:]))
                matches = sum(
                    sum(abs(actual - expected) for actual, expected in zip(pixel, target)) < 100
                    for pixel in image.crop(box).get_flattened_data()
                )
                self.assertGreater(matches, 3, f"Marker {color} near {box} was lost")

    def test_detects_crops_and_preserves_receipt_edges(self):
        cases = {
            "well-lit": (BASE_CORNERS, (720, 1100), {}),
            "very-long": ([(292, 55), (734, 51), (741, 3700), (288, 3710)], (1080, 3780), {}),
            "tilted": ([(303, 74), (589, 173), (292, 1024), (38, 936)], (720, 1100), {}),
            "strong-perspective": ([(301, 76), (452, 106), (581, 1031), (102, 986)], (720, 1100), {}),
            "complex-background": (BASE_CORNERS, (720, 1100), {"clutter": True}),
            "shadows-and-glare": (BASE_CORNERS, (720, 1100), {"shadow": True}),
            "wrinkled": (BASE_CORNERS, (720, 1100), {"wrinkles": True}),
        }
        for name, (corners, size, options) in cases.items():
            with self.subTest(name=name):
                self.page.goto(self.url + "/?scannerMetrics=1")
                type(self).last_upload = None
                self.pick(receipt_image(corners, size, format="JPEG", **options), "image/jpeg")
                self.preview()
                self.assertIsNone(self.last_upload)
                response = self.confirm()
                self.check_markers(self.last_upload)
                dimensions = response.json()
                self.assertLess(dimensions["width"], size[0] * .8)
                if name == "very-long":
                    self.assertGreater(dimensions["height"], 3072)
                if os.getenv("SMARTPRINT_SCANNER_BENCHMARK"):
                    report = self.page.evaluate("window.scannerReports.at(-1)")
                    print(f"\n{name}: {json.dumps(report)}")

    def test_drop_opens_cropped_preview_and_can_return_to_full_image(self):
        self.page.goto(self.url)
        self.page.locator("#drop-zone").evaluate("""
            (zone, bytes) => {
              const transfer = new DataTransfer();
              transfer.items.add(new File([new Uint8Array(bytes)], "ticket.png", { type: "image/png" }));
              zone.dispatchEvent(new DragEvent("drop", { bubbles: true, cancelable: true, dataTransfer: transfer }));
            }
        """, list(receipt_image(BASE_CORNERS)))
        preview = self.preview()
        self.assertLess(preview.evaluate("image => image.naturalWidth"), 720)
        self.page.locator("#edit-crop").click()
        expect(self.page.locator("#scanner-editor")).to_be_visible()
        self.preview("#preview-original")
        self.assertEqual(self.confirm().json()["width"], 720)

    def test_desktop_gallery_crops_receipt_instead_of_light_background(self):
        self.page.set_viewport_size({"width": 1366, "height": 900})
        corners = [(445, 100), (747, 103), (750, 890), (447, 890)]
        for background in [{"background": "#e4dfd5"}, {"backing_sheet": (25, 24, 1090, 975)}]:
            with self.subTest(**background):
                self.page.goto(self.url)
                self.pick(receipt_image(corners, (1120, 1000), format="JPEG", **background), "image/jpeg")
                self.preview()
                dimensions = self.confirm().json()
                self.assertLess(dimensions["width"], 400)
                self.assertLess(dimensions["height"], 875)
                self.check_markers(self.last_upload)

    def test_falls_back_to_full_image_or_manual_crop(self):
        self.page.goto(self.url + "/?scannerMetrics=1")
        self.pick(encode(Image.new("RGB", (850, 1260), "#ddd")))
        expect(self.page.locator("#status")).to_contain_text("Ajusta el recorte manualmente")
        expect(self.page.locator("#preview-crop")).to_be_disabled()
        handle = self.page.get_by_role("button", name="Esquina superior izquierda")
        handle.focus()
        handle.press("Shift+ArrowRight")
        handle.press("Shift+ArrowDown")
        expect(self.page.locator("#crop-outline")).to_have_attribute("points", "5,5 100,0 100,100 0,100")
        # A pointer drag updates the same crop in image coordinates.
        bounds = self.page.locator("#original-image").bounding_box()
        corner = handle.bounding_box()
        self.page.mouse.move(corner["x"] + corner["width"] / 2, corner["y"] + corner["height"] / 2)
        self.page.mouse.down()
        self.page.mouse.move(bounds["x"] + .10 * bounds["width"], bounds["y"] + .10 * bounds["height"])
        self.page.mouse.up()
        first = self.page.locator("#crop-outline").get_attribute("points").split()[0]
        self.assertAlmostEqual(float(first.split(",")[0]), 10, delta=1)
        self.assertAlmostEqual(float(first.split(",")[1]), 10, delta=1)
        self.preview("#preview-crop")
        self.assertLess(self.page.locator("#preview").evaluate("img => img.naturalWidth"), 850)
        self.page.locator("#edit-crop").click()
        self.preview("#preview-original")
        self.assertEqual(self.confirm().json()["width"], 850)

    def test_full_image_orients_jpeg_and_does_not_enlarge(self):
        self.page.goto(self.url)
        expect(self.page.locator("#extraction-mode")).to_contain_text("Gemini está desactivado")
        exif = Image.Exif()
        exif[274] = 6
        self.pick(encode(Image.new("RGB", (800, 480), "#eee"), "JPEG", exif=exif), "image/jpeg")
        self.preview("#preview-original")
        dimensions = self.confirm().json()
        self.assertEqual((dimensions["width"], dimensions["height"]), (480, 800))

    def test_downscales_large_image_without_changing_aspect_ratio(self):
        self.page.goto(self.url)
        self.pick(encode(Image.new("RGB", (1920, 3840), "#eee")))
        self.preview("#preview-original")
        dimensions = self.confirm().json()
        self.assertEqual((dimensions["width"], dimensions["height"]), (1024, 2048))

    def test_long_image_remains_usable_after_downscaling(self):
        self.page.goto(self.url)
        self.pick(encode(Image.new("RGB", (300, 9000), "#eee")))
        expect(self.page.locator("#status")).to_contain_text("Ajusta el recorte manualmente")
        for corner in ("superior izquierda", "inferior izquierda"):
            self.page.get_by_role("button", name=f"Esquina {corner}").click(trial=True)
        self.preview("#preview-original")
        dimensions = self.confirm().json()
        self.assertEqual((dimensions["width"], dimensions["height"]), (187, 5600))

    def test_large_crop_warps_at_the_output_size(self):
        self.page.goto(self.url)
        self.pick(receipt_image([(0, 0), (1599, 0), (1599, 3199), (0, 3199)], (1600, 3200)))
        expect(self.page.locator("#status")).to_contain_text("Ajusta el recorte manualmente")
        for corner, keys in {
            "superior izquierda": ("ArrowRight", "ArrowDown"),
            "superior derecha": ("ArrowLeft", "ArrowDown"),
            "inferior derecha": ("ArrowLeft", "ArrowUp"),
            "inferior izquierda": ("ArrowRight", "ArrowUp"),
        }.items():
            handle = self.page.get_by_role("button", name=f"Esquina {corner}")
            for key in keys:
                handle.press(key)
        expect(self.page.locator("#preview-crop")).to_be_enabled()
        self.page.evaluate("""
            () => {
              const draw = CanvasRenderingContext2D.prototype.putImageData;
              window.warpSizes = [];
              CanvasRenderingContext2D.prototype.putImageData = function (pixels, ...args) {
                window.warpSizes.push([pixels.width, pixels.height]);
                return draw.call(this, pixels, ...args);
              };
            }
        """)
        self.preview("#preview-crop")
        self.assertEqual(self.page.evaluate("window.warpSizes"), [[1024, 2048]])
        dimensions = self.confirm().json()
        self.assertEqual((dimensions["width"], dimensions["height"]), (1024, 2048))
        self.check_markers(self.last_upload)

    def test_separate_paper_candidates_leave_crop_for_review(self):
        corners = [(80, 120), (380, 120), (380, 1020), (80, 1020)]
        with Image.open(io.BytesIO(receipt_image(corners, (1100, 1150)))) as image:
            ImageDraw.Draw(image).rectangle((520, 160, 1010, 1000), fill="#faf8f2")
            content = encode(image)
        self.page.goto(self.url)
        self.pick(content)
        expect(self.page.locator("#status")).to_contain_text("Ajusta el recorte manualmente")
        expect(self.page.locator("#scanner-preview")).to_be_hidden()
        self.preview("#preview-original")
        self.confirm()

    def test_rejects_bad_inputs(self):
        self.page.goto(self.url)
        self.pick(b"not an image", "image/gif")
        expect(self.page.locator("#status")).to_contain_text("JPG, PNG o WebP")
        self.pick(b"\xff\xd8\xffnot a valid JPEG", "image/jpeg")
        expect(self.page.locator("#status")).to_contain_text("No se pudo leer")
        self.pick(encode(Image.new("RGB", (180, 400), "white"), "WEBP"), "image/webp")
        expect(self.page.locator("#status")).to_contain_text("poca resolución")
        expect(self.page.locator("#scanner-editor")).to_be_hidden()

    def test_camera_permission_denied_keeps_gallery_available(self):
        self.page.add_init_script("""
            if (!navigator.mediaDevices) Object.defineProperty(navigator, "mediaDevices", { value: {} });
            navigator.mediaDevices.getUserMedia = async () => {
              throw new DOMException("Permission denied", "NotAllowedError");
            };
        """)
        self.page.goto(self.url)
        self.page.locator("#open-camera").click()
        expect(self.page.locator("#status")).to_contain_text("No se concedió acceso")
        expect(self.page.locator("#drop-zone")).to_be_visible()

    def test_camera_without_a_live_track_returns_to_gallery(self):
        self.page.add_init_script("""
            if (!navigator.mediaDevices) Object.defineProperty(navigator, "mediaDevices", { value: {} });
            navigator.mediaDevices.getUserMedia = async () => typeof MediaStream === 'function'
              ? new MediaStream() : { getTracks: () => [], getVideoTracks: () => [] };
        """)
        self.page.goto(self.url)
        self.page.locator("#open-camera").click()
        expect(self.page.locator("#status")).to_contain_text("La cámara no está disponible")
        expect(self.page.locator("#drop-zone")).to_be_visible()

    def test_camera_overlay_capture_retake_and_resource_cleanup(self):
        # A fake track tests lifecycle independently of platform camera permission prompts.
        if not self.page.evaluate("typeof HTMLCanvasElement.prototype.captureStream === 'function'"):
            self.skipTest("This browser build does not expose a canvas-backed fake video stream.")
        self.page.add_init_script("""
            if (!navigator.mediaDevices) Object.defineProperty(navigator, "mediaDevices", { value: {} });
            window.cameraStreams = [];
            navigator.mediaDevices.getUserMedia = async (options) => {
              window.cameraOptions = options;
              const canvas = document.createElement("canvas");
              canvas.width = 720;
              canvas.height = 1100;
              const context = canvas.getContext("2d");
              const frame = () => {
                context.fillStyle = "#41434a";
                context.fillRect(0, 0, 720, 1100);
                context.fillStyle = "#f3ede0";
                context.fillRect(180, 75, 340, 940);
              };
              frame();
              const stream = canvas.captureStream(15);
              window.cameraStreams.push(stream);
              const timer = setInterval(() => {
                if (!stream.active) clearInterval(timer);
                else frame();
              }, 80);
              return stream;
            };
        """)
        self.page.goto(self.url)
        self.page.locator("#open-camera").click()
        self.page.wait_for_function("document.querySelector('#live-outline').getAttribute('points')?.length > 0")
        self.assertEqual(self.page.evaluate("window.cameraOptions.video.facingMode.ideal"), "environment")
        self.page.locator("#capture-photo").click()
        expect(self.page.locator("#status")).to_contain_text("Revisa las esquinas")
        expect(self.page.locator("#scanner-editor")).to_be_visible()
        expect(self.page.locator("#scanner-preview")).to_be_hidden()
        self.assertEqual(self.page.evaluate("window.cameraStreams[0].getTracks()[0].readyState"), "ended")
        self.page.locator("#retake-photo").click()
        expect(self.page.locator("#capture-photo")).to_be_enabled()
        self.page.locator("#close-camera").click()
        self.assertEqual(self.page.evaluate("window.cameraStreams[1].getTracks()[0].readyState"), "ended")
        expect(self.page.locator("#scanner-start")).to_be_visible()

    def test_pending_camera_permission_releases_late_stream(self):
        self.page.add_init_script("""
            if (!navigator.mediaDevices) Object.defineProperty(navigator, "mediaDevices", { value: {} });
            navigator.mediaDevices.getUserMedia = () => new Promise((resolve) => {
              window.finishPermission = () => {
                const track = {
                  readyState: "live",
                  stop() { this.readyState = "ended"; },
                };
                window.lateTrack = track;
                resolve({ getTracks: () => [track] });
              };
            });
        """)
        self.page.goto(self.url)
        self.page.locator("#open-camera").click()
        self.page.locator("#close-camera").click()
        self.page.evaluate("window.finishPermission()")
        self.page.wait_for_function("window.lateTrack.readyState === 'ended'")
        expect(self.page.locator("#scanner-start")).to_be_visible()

    def test_backend_failures_leave_the_preview_available_for_retry(self):
        self.page.goto(self.url)
        self.pick(receipt_image(BASE_CORNERS))
        self.preview()

        def fail(route):
            route.fulfill(status=503, json={"detail": "Servicio temporalmente no disponible."})

        pattern = "**/api/photos"
        self.page.route(pattern, fail, times=1)
        self.page.locator("#submit").click()
        expect(self.page.locator("#status")).to_contain_text("Servicio temporalmente no disponible")
        self.page.route(pattern, lambda route: route.abort(), times=1)
        self.page.locator("#submit").click()
        expect(self.page.locator("#status")).to_contain_text("No se pudo conectar")
        self.page.route(pattern, lambda route: route.fulfill(json={}), times=1)
        self.page.locator("#submit").click()
        expect(self.page.locator("#status")).to_contain_text("No se pudo procesar el ticket")
        expect(self.page.locator("#preview")).to_be_visible()
        self.confirm()

    def test_extraction_displays_normalized_product_name(self):
        self.page.route("**/api/photos", lambda route: route.fulfill(json={
            "media_type": "image/jpeg", "size_bytes": 1000, "width": 340, "height": 970,
            "extraction": {
                "purchase_date": None,
                "purchase_location": None,
                "items": [{
                    "normalized_name": "Leche semidesnatada",
                    "subcategory_id": 72,
                    "quantity": 2,
                    "weight_kg": None,
                    "unit_price": 0.95,
                    "line_total": 1.90,
                    "review_reasons": [],
                }],
            },
        }), times=1)
        self.page.goto(self.url)
        self.pick(receipt_image(BASE_CORNERS))
        self.preview()
        self.page.locator("#submit").click()
        details = self.page.locator("#extraction-result")
        expect(details.get_by_role("heading", name="Leche semidesnatada")).to_be_visible()
        expect(details).not_to_contain_text("Texto del ticket")

    def test_deletes_individual_products_and_history_without_confirmation(self):
        save_receipt(self.database_path, Ticket(
            purchase_date=None,
            purchase_location="Tienda de prueba",
            items=[
                {"normalized_name": "Leche semidesnatada", "quantity": 2, "weight_kg": None,
                 "line_total": 2, "subcategory_id": 72},
                {"normalized_name": "Manzana Golden", "quantity": 1, "weight_kg": None,
                 "line_total": 1, "subcategory_id": 27},
            ],
        ))
        self.page.goto(self.url)
        entry = self.page.locator("#saved-product-groups").get_by_text("Leche semidesnatada")
        expect(entry).to_be_visible()
        expect(self.page.locator("#delete-history")).to_be_visible()
        self.page.get_by_role("button", name="Borrar Leche semidesnatada").click()
        expect(self.page.locator("#saved-products-status")).to_have_text("Producto borrado.")
        expect(entry).to_have_count(0)
        expect(self.page.locator("#saved-product-groups").get_by_text("Manzana Golden")).to_be_visible()

        self.page.reload()
        self.page.locator("#delete-history").click()
        expect(self.page.locator("#saved-products-status")).to_have_text("Historial borrado.")
        self.page.reload()
        expect(self.page.locator("#saved-products-status")).to_have_text("Aún no hay productos guardados.")

    def test_missing_opencv_leaves_full_image_available(self):
        self.page.route("**/vendor/opencv-4.12.0.js", lambda route: route.abort())
        self.page.goto(self.url)
        self.pick(receipt_image(BASE_CORNERS))
        expect(self.page.locator("#status")).to_contain_text("El recorte no está disponible")
        expect(self.page.locator("#preview-crop")).to_be_disabled()
        self.preview("#preview-original")
        self.confirm()

    def test_opencv_load_recovers_on_a_new_scan(self):
        self.page.route("**/vendor/opencv-4.12.0.js", lambda route: route.abort(), times=1)
        self.page.goto(self.url)
        ticket = receipt_image(BASE_CORNERS)
        self.pick(ticket)
        expect(self.page.locator("#status")).to_contain_text("El recorte no está disponible")
        self.page.locator("#retake-photo").click()
        self.pick(ticket)
        self.preview()
        self.confirm()

    def test_old_extraction_stays_hidden_during_a_new_scan(self):
        self.page.route("**/api/photos", lambda route: route.fulfill(json={
            "media_type": "image/jpeg", "size_bytes": 1000, "width": 340, "height": 970,
            "extraction": {
                "purchase_date": None,
                "purchase_location": None,
                "items": [{
                    "normalized_name": "Ticket anterior", "subcategory_id": None,
                    "quantity": None, "weight_kg": None, "unit_price": None, "line_total": None,
                }],
            },
        }), times=1)
        self.page.add_init_script("""
            const realFetch = window.fetch;
            window.fetch = (url, options) => {
              if (url !== '/api/categories') return realFetch(url, options);
              return new Promise((resolve) => {
                window.finishCategories = () => resolve(Response.json([]));
              });
            };
        """)
        self.page.goto(self.url)
        self.pick(receipt_image(BASE_CORNERS))
        self.preview()
        self.page.locator("#submit").click()
        self.page.wait_for_function("typeof window.finishCategories === 'function'")
        self.pick(encode(Image.new("RGB", (720, 1100), "#eee")))
        expect(self.page.locator("#scanner-editor")).to_be_visible()
        self.page.evaluate("""async () => {
            window.finishCategories();
            await new Promise((resolve) => requestAnimationFrame(() => requestAnimationFrame(resolve)));
        }""")
        expect(self.page.locator("#extraction-result")).to_be_hidden()


if __name__ == "__main__":
    unittest.main()
