# SmartPrint

SmartPrint scans purchase receipts in the browser. Open the camera or choose an image from the gallery, adjust the crop, and review the resulting JPEG before submitting it. FastAPI validates the JPEG in memory. When Gemini is enabled, the server extracts and classifies the products and saves a local draft. The server discards the photo when the request finishes.

SmartPantry is the broader project. Its goal is to record purchases from receipts, track pantry stock, and generate shopping lists. SmartPrint uploads receipts, extracts their contents, and saves the results as local drafts.

See the [maintainer guide](#maintainer-guide) for how to change the code and the [scalability and maintainability audit](#scalability-and-maintainability-audit) for the risks to address before broader use.

## Project structure

```text
Backend/
  app.py, run_gemini.py, requirements.txt
  benchmark_receipts.py, receipt_benchmark_cases.py
  catalog.py, database.py
  ai/                     # Extraction, classification, and data contracts
  data/                   # Catalog and SQLite schema
Frontend/
  index.html
  static/
    styles.css, upload.js # Page styles, extraction results, and saved products
    scanner/
      scanner.js          # Capture, review, and confirmation flow
      scanner-view.js, scanner.css
      camera.js, opencv.js
      document-detector.js, geometry.js
      image-pipeline.js, config.js, receipt-api.js
    vendor/               # Local OpenCV.js installation
tests/
  test_extraction.py, test_processor.py, test_benchmark.py
  scanner_browser.py
```

## Run locally on Windows

With Python 3.13 installed, run these commands from the project directory in PowerShell.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r Backend/requirements.txt
```

Download and verify the official OpenCV.js 4.12.0 build once. The JavaScript and WebAssembly are in the same file. FastAPI serves it from the same origin and the browser loads it when the scanner needs it. [OpenCV.js documentation](https://docs.opencv.org/4.12.0/d0/d84/tutorial_js_usage.html)

```powershell
$scannerOpenCv = Join-Path ([System.IO.Path]::GetTempPath()) 'smartprint-opencv-4.12.0.js'
$scannerHash = 'C7D6967284ACC7EB50897EEB4186690444396BBE834AEB7CAF7A565285976829'
Invoke-WebRequest -Uri 'https://docs.opencv.org/4.12.0/opencv.js' -OutFile $scannerOpenCv -ErrorAction Stop
if ((Get-FileHash -LiteralPath $scannerOpenCv -Algorithm SHA256).Hash -ne $scannerHash) {
    throw 'The downloaded OpenCV.js file did not match the expected SHA-256.'
}
New-Item -ItemType Directory -Force -Path Frontend/static/vendor | Out-Null
Move-Item -LiteralPath $scannerOpenCv -Destination Frontend/static/vendor/opencv-4.12.0.js -Force
```

```powershell
.\.venv\Scripts\python.exe -m uvicorn --app-dir Backend app:app --reload
```

Open [SmartPrint](http://127.0.0.1:8000). Use **Abrir cámara** or **Elegir foto de la galería**. Photos chosen from the gallery or dropped on the page open a cropped preview automatically when the receipt edges are detected. Use **Ajustar recorte o usar imagen completa** if needed. You can drag the corners or move them with the arrow keys, then choose **Previsualizar recorte**. Check that the header, all lines, and the total are visible before selecting **Confirmar y procesar ticket**. The gallery accepts JPG, PNG, and WebP up to 25 MB and 25 megapixels. Export HEIC/HEIF photos as JPEG before choosing them from the gallery.

### Try the camera over HTTPS on a phone

1. Start SmartPrint using one of the local commands. For a tunnel test, use validation mode and a sample receipt. You can point `SMARTPRINT_DATABASE_PATH` at a separate test database before starting the server.
2. Install `cloudflared` and run the following command in another PowerShell window. A Quick Tunnel URL is reachable while the process runs. [Cloudflare Quick Tunnels](https://developers.cloudflare.com/pages/how-to/preview-with-cloudflare-tunnel/)

   ```powershell
   cloudflared tunnel --url http://127.0.0.1:8000
   ```

3. Open the generated `https://…trycloudflare.com` link in Safari on iOS or Chrome on Android, select **Abrir cámara**, and accept camera access.
4. Check the rear camera, outline alignment in portrait and landscape, dragging corners with a finger, preview readability, and confirmation. Repeat with a long receipt, reflections, and folds. Deny camera access once to verify that the gallery remains available. Check that the camera indicator turns off after capture and when closing the camera.
5. Stop the tunnel with Ctrl+C when finished.

### Scanner design and metrics

- The browser requests the rear camera where available, samples a frame every 260 ms at up to 480 pixels on its longest side, and runs a separate detection pass at up to 960 pixels after capture. Perspective correction samples the full oriented image and writes at the normalized output size. The stream is released after capture, on close, and when leaving the camera view.
- The upstream jscanify implementation selects the largest contour and derives corners by quadrant. OpenCV.js is used directly to compare convex candidates from an edge map and a light-paper mask, score contrast along each edge, and preserve a small margin around the receipt. Confirm the result visually, especially when another light object occupies much of the frame. [jscanify source](https://github.com/puffinsoft/jscanify/blob/master/src/jscanify.js)
- The pipeline keeps color, avoids binarizing the submitted photo, and preserves aspect ratio. It starts at JPEG quality 0.88, with 1024 × 3072 px as a reference and up to 5600 px on the long side for narrow receipts. It keeps the original pixels until successful submission or replacement. The browser sends the JPEG as the raw body of `POST /api/photos`.
- Add `?scannerMetrics=1` to the URL and view the browser console to inspect `image_processing` and `latency_ms`. Total normalization adds decoding or capture, detection, crop, perspective, resize, and encoding, excluding time spent editing and loading OpenCV.js. HTTP time includes the server response and processing. The camera provides unencoded video frames, so source file size and compression ratio are null for camera captures. The ratio for gallery images is the percentage change in encoded size and can be negative for an already compressed source.
- Automatic detection works best on a flat, fully visible receipt against a contrasting background. For still photos, the scanner checks weaker edges and the distribution of printed details to distinguish the receipt from larger sheets behind it. When outlines are ambiguous or missing, the scanner opens the manual crop editor and enables the crop preview after a corner is adjusted. Use **Usar imagen completa** to keep the entire photo. If OpenCV.js cannot load, the full image can still be normalized and sent.

On desktop Chrome with a Ryzen 7 9700X, seven synthetic JPEGs took about 40–74 ms to normalize. The local FastAPI request took 4.4–5.7 ms in validation mode. The long receipt changed from 1080 × 3780 px and 102,775 bytes to 451 × 3712 px and 56,117 bytes. These measurements exclude the first OpenCV.js load, Cloudflare Tunnel, and Gemini processing.

## Enable receipt extraction

The app starts in photo validation mode by default. To start it with Gemini, create an API key and run the launcher from the project directory in PowerShell. [Gemini API keys](https://aistudio.google.com/apikey)

```powershell
.\.venv\Scripts\python.exe .\Backend\run_gemini.py
```

The launcher uses `GEMINI_API_KEY` if it is already set. Otherwise it prompts for the key without displaying it and keeps it in the server process for that run. When Uvicorn finishes starting, keep PowerShell open and use the local app. [Open SmartPrint](http://127.0.0.1:8000)

To diagnose a Gemini error while SmartPrint is running, execute `.\.venv\Scripts\python.exe .\Backend\run_gemini.py --diagnostico` in another PowerShell window. This checks access to the configured model and runs an extraction on a blank synthetic image. It prints the provider detail in that terminal and leaves the purchase database untouched.

| Environment variable | Purpose |
| --- | --- |
| `SMARTPRINT_AI_PROVIDER` | `gemini` enables extraction. `none` is the default and returns image metadata only. |
| `GEMINI_API_KEY` | Server-side secret required when Gemini is enabled. |
| `SMARTPRINT_GEMINI_EXTRACTION_MODEL` | Optional model ID for the image request. It must support images and structured output. Defaults to `gemini-3.1-flash-lite`. |
| `SMARTPRINT_GEMINI_CLASSIFICATION_MODEL` | Optional text model override for `flash-two-calls`. It must support structured output. Defaults to `gemini-3.1-flash-lite`. |
| `SMARTPRINT_GEMINI_VARIANT` | Optional override for the branch default defined in `Backend/ai/variant.py`. |
| `SMARTPRINT_GEMINI_MODEL` | Legacy fallback for the extraction model when its new setting is absent. |
| `SMARTPRINT_DATABASE_PATH` | Optional path to the SQLite file. Defaults to `Backend/data/smartprint.sqlite3`. |

With Gemini enabled, the server selects the pipeline defined by the checked-out benchmark branch, unless `SMARTPRINT_GEMINI_VARIANT` overrides it.

| Branch | Pipeline | Receipt processing |
| --- | --- | --- |
| `benchmark/flash-single` | `flash-single` | One Gemini 3.1 Flash-Lite interaction reads the image and returns purchase fields and subcategory IDs together. |
| `benchmark/flash-two-calls` | `flash-two-calls` | Gemini 3.1 Flash-Lite reads the image. A separate Flash-Lite interaction classifies the normalized names. |
| `benchmark/flash-decision` | `flash-decision` | Gemini 3.1 Flash-Lite reads the image. One Gemini Decision 1 request classifies the normalized names with a choice question per identifiable line. |

Interactions use `store=false`. The split pipelines send temporary line IDs and normalized names to their text stage and merge assignments by ID in the original order. They skip the text request for empty receipts. Decision 1 also skips unnamed products. A failed text stage preserves the draft and marks classification incomplete. An explicit `null` leaves a product pending review. Each provider stage has a 30-second limit. [Gemini 3.1 Flash-Lite](https://aistudio.google.com/docs/models/gemini-3.1-flash-lite) · [Gemini Decisions API](https://aistudio.google.com/docs/decisions-api) · [Gemini Interactions API](https://aistudio.google.com/docs/interactions-overview)

To support another provider, implement `ReceiptExtractor.extract` or `ProductClassifier.classify` and inject the adapter into `ReceiptProcessor` in `Backend/ai/__init__.py`. Adapters raise `ReceiptExtractionError` for provider or response failures and `TimeoutError` for timeouts. The upload API uses the same final ticket contract with either adapter.

Use a sample receipt for the first live check. Google handles requests under its API terms. [Interactions data retention](https://aistudio.google.com/docs/interactions-overview#data-storage-retention) · [Gemini data use terms](https://aistudio.google.com/docs/terms)

## Benchmark the receipt pipelines

Run the same suite from any benchmark branch. The first command uses fixtures and mocked HTTP responses to verify the runner. The second runs the pilot against Google, using `GEMINI_API_KEY` from the process or prompting for it with hidden input.

```powershell
$report = Join-Path $env:LOCALAPPDATA 'SmartPrint\benchmarks\live.json'
.\.venv\Scripts\python.exe .\Backend\benchmark_receipts.py
.\.venv\Scripts\python.exe .\Backend\benchmark_receipts.py --live --output $report
```

The default benchmark runs every pipeline once on eight synthetic Spanish receipts and one negative control, for nine visual requests per pipeline and up to 43 API requests in total. Cases include abbreviations, weighed items, repeated products, a discount, skew, faded print, an unreadable name, an item outside the taxonomy, and a longer receipt. Use `--variant` to select one pipeline and `--repeats` for repeated trials. Each pipeline uses the same labelled cases, exact image bytes, and pinned provider models. Trial order rotates across images and repetitions. The runner exercises the application's receipt processor without writing to SQLite or invoking the browser scanner.

Before each visual request is sent, the runner decodes the inline image and verifies that the bytes match the expected PNG by SHA-256. The visual input contains one image and a fixed instruction to read it. Reference labels and receipt transcriptions stay outside the visual request. In each split pipeline the subsequent classification request receives text from the image extraction stage. The report records the input kind, image MIME type, and checked image digest for each visual call.

- **Latency.** The pipeline timer measures from receipt processing to a validated ticket or failure. Each HTTP timer measures from request dispatch through reading the response body. The report includes medians, nearest-rank p95, and sample counts. With nine cases, p95 is the slowest sample, so it describes this benchmark run only.
- **Cost.** The report estimates USD from the token usage returned by each API and the published standard paid-tier rates. It includes thinking tokens and discounts cached Flash-Lite input when reported. Samples without sufficient metadata have an unknown cost. The estimate can differ from the actual bill, including on the free tier. [Gemini API pricing](https://aistudio.google.com/docs/pricing)
- **Quality.** The report scores line precision, recall and F1, quantity/weight/total accuracy, date/store accuracy, and correct taxonomy leaf IDs. Names match against the labelled names and aliases after case, accent and whitespace normalization. Classification accuracy across all expected lines penalizes missed extraction. Accuracy on matched lines and correct abstention help assess classification on products the image model recognized. The small synthetic suite is a smoke test for model quality. For a production comparison, expand the labelled suite to representative photos and increase repetitions.

Use the JSON output to inspect the summary per variant and each call's model, endpoint, HTTP status, token usage, latency, cost estimate, and corresponding quality metrics. The benchmark exits with status 1 when any ticket fails or a split classification is incomplete, and still writes the report.

## Local database

The server creates the SQLite tables at startup. `receipts` stores the date and store once per ticket. `receipt_items` stores the lines in receipt order and links to `subcategories`. Each subcategory links to its parent in `categories`. The project includes a snapshot of the 26 categories and 152 subcategories fetched on December 1, 2026. [Mercadona catalog](https://tienda.mercadona.es/api/categories/)

A successful extraction with purchase lines saves the ticket and its lines in one transaction. Validation-only uploads and empty extractions leave the receipt tables empty of those uploads. Drafts are stored even when a line is pending review. Each successful submission creates a draft. The local database is ignored by Git.

New lines store a single product name in `normalized_name`. Older databases can still display the printed name on lines where it is the only name available.

Prices are JSON numbers in euros. Python validates them as `Decimal`, and SQLite stores the decimal representation as text to preserve the value. When summing prices in Python, parse the stored text with `Decimal`.

In **Productos guardados**, **Borrar** removes one purchase line and **Borrar historial** clears all saved tickets and their lines. Both actions are immediate and available to anyone who can open the app. Deleting the last line of a ticket also removes its header. The category catalog is preserved.

## API

### `POST /api/photos`

Send the raw bytes of a single image as the request body and set `Content-Type` to its media type.

| Input | Meaning |
| --- | --- |
| `Content-Type` | Required header. Accepted values are `image/jpeg`, `image/png`, and `image/webp`. |
| Request body | Required image bytes. The body must contain at least one byte and at most 10,000,000 bytes. The decoded image may contain up to 25,000,000 pixels. |

For example, send a local file named `ticket.png` from PowerShell.

```powershell
curl.exe -H "Content-Type: image/png" --data-binary "@ticket.png" http://127.0.0.1:8000/api/photos
```

An HTTP `200` response contains the following JSON fields.

| Field | Type | Meaning |
| --- | --- | --- |
| `media_type` | String | Validated media type of the uploaded file. |
| `size_bytes` | Integer | Number of bytes in the original image. |
| `width` | Integer | Image width in pixels. |
| `height` | Integer | Image height in pixels. |
| `extraction` | Object | Included when AI extraction is enabled. Contains the receipt metadata and the `items` array in receipt order. |
| `receipt_id` | Integer | Included when at least one extracted line is saved to SQLite. |
| `classification_incomplete` | Boolean | Included when the text stage fails or returns missing or invalid mappings. |

For example, a single-item receipt can produce this `extraction` object.

```json
{
  "purchase_date": "2026-11-28",
  "purchase_location": "Supermercado de ejemplo",
  "items": [
    {
      "normalized_name": "Leche semidesnatada",
      "subcategory_id": 72,
      "quantity": 2,
      "weight_kg": null,
      "price_per_kg": null,
      "unit_price": 0.95,
      "line_total": 1.90,
      "needs_review": false,
      "review_reasons": []
    }
  ]
}
```

`normalized_name` is the readable product name with recognizable abbreviations expanded. `quantity` counts pieces or packages. For an item sold by weight, `weight_kg` gives the measured purchase weight and `quantity` is `null`. `line_total` gives the printed amount in euros for the full line.

Python calculates `unit_price` by dividing the line total by the measured weight for weighted items or by the number of units for other purchases. Weighted prices are rounded to two decimal places and also returned as `price_per_kg`. Prices per piece or package are rounded to six decimal places. The calculation returns `null` if an input is missing. Unreadable or ambiguous fields are returned as `null`. The `items` array is empty when there are no identifiable purchase lines.

SmartPrint sets `needs_review` when `review_reasons` lists a missing product name, subcategory, or line total. Quantity and weight are nullable and may both be unknown on a valid line. The web page shows each review reason. Saved products use these same calculation and review rules, including tickets recorded before the rules changed.

Errors include a `detail` field with a message displayed by the browser.

| Status | Meaning |
| --- | --- |
| `413` | The upload exceeds the byte limit. |
| `415` | The media type is missing or unsupported. |
| `422` | The image is empty, unreadable, mismatched with the declared media type, or too large in pixels. |
| `500` | The extracted ticket could not be saved to SQLite. |
| `502` | The provider request failed or the response did not match the ticket schema. The message identifies known Gemini errors such as a rejected API key, a project restriction, or a rejected schema. |
| `504` | The extraction exceeded the 30-second time limit. |

The browser checks file type and size before upload for immediate feedback. The API independently enforces the limits for every caller and verifies the image by decoding it. When changing limits, check `Backend/app.py`, `Frontend/static/scanner/config.js`, and the input checks in `Frontend/static/scanner/image-pipeline.js`. For a new gallery format, also update the picker in `Frontend/index.html`.

### `GET /api/categories`

Returns the catalog groups and their subcategories. The browser uses their IDs to display the category path for an extracted item.

### `GET /api/products`

Returns the saved purchase lines with their stable IDs, date, store, quantities, euro prices, and resolved category names. The **Productos guardados** section groups these lines by category and subcategory and updates after each saved ticket. Purchases of the same product on different tickets appear separately.

### `GET /api/status`

Returns `extraction_enabled` for the scanner UI from the provider configuration held by the app process.

### `DELETE /api/products/{item_id}` and `DELETE /api/receipts`

The first endpoint removes one purchase line by the stable ID returned from `GET /api/products`. The second clears all saved tickets and lines. Both return HTTP `204` if the deletion succeeds or the target is already absent.

## Maintainer guide

### Request flow and ownership

1. FastAPI serves the HTML page, ES modules, and API on the same origin. On a phone, Cloudflare Tunnel forwards that origin from HTTPS to the local FastAPI process.
2. The browser decodes the gallery photo or captures a video frame. It detects a crop, lets the user review or edit the corners, and prepares a JPEG for preview.
3. On confirmation, the browser sends the JPEG bytes to `POST /api/photos`. FastAPI checks the content type, size, and decoded dimensions. In validation mode, it returns metadata at this point.
4. With Gemini enabled, the server extracts the receipt with the vision adapter, classifies the normalized names in a separate text request, and merges classifications by temporary line ID. A failure during classification can still produce a saved ticket for review.
5. SQLite persists the ticket header and its purchase lines together. The browser renders the result and reloads the purchase history from `GET /api/products`.

| Area | Main functions | Contract to preserve |
| --- | --- | --- |
| Camera and scanner | [`openCamera`](Frontend/static/scanner/camera.js), [`mountScanner`](Frontend/static/scanner/scanner.js), [`scannerView`](Frontend/static/scanner/scanner-view.js) | The controller owns scan state, media tracks, the source canvas, and preview URLs. The view handles DOM and input events. Opening a new scan stops the previous camera stream and discards stale results. |
| Image processing | [`loadOpenCV`](Frontend/static/scanner/opencv.js), [`createDocumentDetector`](Frontend/static/scanner/document-detector.js), [`normalizePhoto`](Frontend/static/scanner/image-pipeline.js) | Crop points are clockwise from the upper-left corner and normalized to the image. Keep the original canvas available for manual cropping and release temporary OpenCV matrices. Upload the same encoded JPEG shown in the approved preview. |
| Browser API | [`submitReceipt`](Frontend/static/scanner/receipt-api.js), [`loadSavedProducts` and `deletePurchases`](Frontend/static/upload.js) | Uploads use a raw body and the image MIME type. Keep a preview available after request failure. Use the stable purchase-line ID for single-item deletion. |
| Backend HTTP | [`lifespan`, `read_dimensions`, and `upload_photo`](Backend/app.py) | Initialize SQLite and the provider once per process. Offload synchronous image decoding and receipt writes from the async upload handler. Preserve validation-only mode and the error contract. |
| Receipt domain | [`ReceiptProcessor.process`](Backend/ai/processor.py) and [`ReceiptItem`](Backend/ai/contracts.py) | Keep receipt order independent of the classifier's output order. Derive price per unit or kilogram from the line total and quantity or weight. Missing identifiers and prices remain nullable and can trigger review. |
| Gemini adapter | [`GeminiReceiptExtractor.extract`, `GeminiProductClassifier.classify`, and `open_gemini_client`](Backend/ai/gemini.py) | Both stages share the process HTTP client. Translate upstream errors into safe client messages. Keep transport-specific schema adjustments separate from strict local model validation. |
| Persistence | [`initialize_database`, `save_receipt`, and `list_saved_products`](Backend/database.py) | Keep header and line changes atomic. Preserve exact decimal values and the display fallback for older rows. A purchase-line ID stays stable when a receipt is partially deleted. |

### How to make changes

- **Extraction fields**. Update the Pydantic contracts and Gemini prompt together. Check the extraction schema without classification fields, the saved representation, the UI rendering, and the mocked response fixtures. Classification accepts only known subcategory IDs from the local catalog.
- **Scanner behavior**. Keep device access in `camera.js`, DOM operations in `scanner-view.js`, and selection and confirmation in `scanner.js`. Keep detection on the downsampled surface and apply the final transform to the oriented source. Verify desktop gallery selection, manual editing, and a real mobile camera when changing media behavior.
- **Persistence**. Keep SQL in `Backend/database.py` and the target schema in `Backend/data/schema.sql`. Test additions against both a new database and a copy of the preceding schema, including the legacy printed-name column and stable-ID backfill. Verify rollback and catalog preservation when changing deletion behavior.
- **Provider troubleshooting**. Use `GET /api/status` to establish the mode. Use `run_gemini.py --diagnostico` for a live test with a synthetic image. Use the mocked transport tests for routine changes and inspect the server log for the extraction or classification stage that failed.
- **Release checks**. Use the backend and browser commands below. Playwright covers camera behavior with simulated streams, gallery and drag-and-drop input, browser-to-API upload, and keyboard and pointer crop editing. Check camera permission, actual orientation, and Safari behavior on physical hardware before treating browser automation as device coverage.

## Scalability and maintainability audit

The current architecture suits a single-host scanner with a modest purchase history. The priorities below are based on the code and local checks. Production throughput and mobile memory use still need measurement.

| Priority | Finding and impact | Recommended change |
| --- | --- | --- |
| Critical for a public origin | The [upload, list, and delete routes](Backend/app.py) have no application authentication. A visitor who can reach the origin can read or delete purchases and submit work using the server's Gemini quota. | Restrict access at the deployment perimeter before using Gemini and personal receipts on a shared URL. Use a separate database and validation mode for public demos. [Cloudflare Quick Tunnel access](https://developers.cloudflare.com/tunnel/get-started/quick-tunnels/#restrict-access-by-email) |
| High as history grows | [`list_saved_products`](Backend/database.py) materializes all rows. The API validates and serializes each row and [the page](Frontend/static/upload.js) sorts it and creates DOM nodes for the full history. | Add server-side filtering and cursor pagination with a stable sort. Use a bounded list in the browser. Confirm the query plan before adding indexes. |
| High with concurrent scans | [`upload_photo`](Backend/app.py) buffers up to 10 MB per request, decodes the image, and awaits up to two sequential Gemini stages. Each stage has a 30-second budget. Concurrent requests share the provider quota, and retrying an upload after a lost response can create a second ticket. | Set an explicit in-flight budget and track timeouts and quota responses. Introduce an idempotency key before adding automatic retries. Consider a queue and job status only if observed latency exceeds the interactive budget. [Gemini rate limits](https://aistudio.google.com/docs/rate-limits) |
| High for concurrent writes or multiple hosts | [SQLite operations](Backend/database.py) use short transactions and foreign keys, with one database file on one host. Startup also acquires a write lock for backfill and catalog updates. | Measure write-lock contention, test backup and restore, and evaluate WAL on a supported SQLite version if reads and writes regularly overlap on the same host. Consider a server database when independent application hosts need shared writes. [SQLite WAL concurrency](https://sqlite.org/wal.html#concurrency) |
| Medium on phones | [The scanner](Frontend/static/scanner/image-pipeline.js) decodes a gallery image before checking its pixel count. A 25-megapixel RGBA canvas alone can occupy about 100 MB. Cropping allocates additional copies and the on-demand OpenCV script is about 10.9 MB before transfer compression. | Test large and long receipts on representative phones. Measure initial load, long tasks, and peak memory. Prioritize a smaller decode allocation if memory is the limit. Evaluate a worker if steady-state processing blocks interaction. |
| Medium as the codebase grows | There is no automated CI configuration in the repository. Schema compatibility currently depends on [startup checks](Backend/database.py), and the [Gemini adapter](Backend/ai/gemini.py) depends on a provider revision and response shape. | Add CI for Python and browser tests, version future schema changes, and use recorded and sanitized provider responses as fixtures. Add a request ID and server timings for decoding, extraction, classification, and database writes. |

### Local history benchmark

Measured on December 6, 2026, using FastAPI's in-process test client on Windows with a Ryzen 7 9700X. The fixture used a temporary SQLite database in its default rollback-journal mode, ten synthetic lines per ticket, and validation mode. The table shows the median of seven sequential requests after warm-up and the uncompressed JSON response size. Network transfer, browser rendering, concurrent users, and Gemini are outside this measurement.

| Saved lines | Median `GET /api/products` time | Response bytes |
| ---: | ---: | ---: |
| 100 | 1.8 ms | 37,421 |
| 1,000 | 7.7 ms | 374,201 |
| 10,000 | 73.9 ms | 3,742,001 |

## Run the tests

Run the backend tests from the repository root. They use in-memory images and a simulated Gemini endpoint.

```powershell
$env:PYTHONPATH = 'Backend'
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Install Playwright as a development dependency, with Chromium or an existing Chrome installation, and install the pinned OpenCV.js file from the setup above. The browser tests talk to a local FastAPI server with a temporary database and Gemini disabled. They simulate camera streams and failures, exercise crop and preview with generated receipts, and check that marks at all four corners survive the JPEG sent to the server.

```powershell
.\.venv\Scripts\python.exe -m pip install playwright==1.65.2
.\.venv\Scripts\python.exe -m playwright install chromium
$env:PYTHONPATH = 'Backend'
.\.venv\Scripts\python.exe tests/scanner_browser.py -v
```

Set `$env:SMARTPRINT_TEST_BROWSER = 'chrome'` in PowerShell to use installed Chrome in place of the downloaded Chromium. Set `$env:SMARTPRINT_TEST_ENGINE = 'webkit'` and install the Playwright WebKit browser to run the same suite there. Unset `SMARTPRINT_TEST_BROWSER` when switching to WebKit. The simulated live feed needs `canvas.captureStream()`, which the Windows WebKit build omits. Set `$env:SMARTPRINT_SCANNER_BENCHMARK = '1'` to print the measurements for the synthetic receipts. Confirm real camera behavior and text readability on iOS and Android using the HTTPS steps above.
