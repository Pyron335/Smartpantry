"""Serve the upload page and extract structured receipt data from photos."""

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import date
from io import BytesIO
from os import getenv, getpid
from pathlib import Path
from sqlite3 import Error as SQLiteError
from time import perf_counter_ns

from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image
from pydantic import BaseModel, computed_field

from ai import DEFAULT_GEMINI_MODEL, configured_processor, gemini_extraction_model
from ai.contracts import ReceiptExtractionError, ReceiptItem, Ticket
from ai.decision import DECISION_MODEL, DECISION_PROMPT_HASH
from ai.gemini import CLASSIFICATION_PROMPT, COMBINED_PROMPT, EXTRACTION_PROMPT
from ai.processor import ReceiptPipeline
from ai.variant import DEFAULT_VARIANT
from benchmark_trace import PROCESS_STARTED_NS, RUNTIME_ID, TRACE_ID, ReceiptTraceMiddleware, fingerprint, phase
from catalog import CATEGORIES, Category
from database import (
    DEFAULT_DATABASE_PATH,
    delete_saved_product,
    delete_saved_receipts,
    initialize_database,
    list_saved_products,
    save_receipt,
)


# Resolve frontend files relative to this module so their location is independent
# of the server's working directory.
WEB_DIR = Path(__file__).resolve().parent.parent / "Frontend"

# Bound the upload in bytes and the decoded image in pixels. The format map ties
# the HTTP media type to the Pillow decoder that is allowed to open the upload.
MAX_PHOTO_BYTES = 10_000_000
MAX_PHOTO_PIXELS = 25_000_000
PHOTO_FORMATS = {"image/jpeg": "JPEG", "image/png": "PNG", "image/webp": "WEBP"}
logger = logging.getLogger(__name__)
TRACE_DIR = getenv("SMARTPRINT_BENCHMARK_TRACE_DIR")


@asynccontextmanager
async def lifespan(application: FastAPI) -> AsyncIterator[None]:
    """Prepare the database and open the receipt processor for this run.

    Parameters
    ----------
    application : FastAPI
        Application whose state holds the configured processor.

    Yields
    ------
    None
        Lets FastAPI serve requests until shutdown closes the adapter.
    """
    database_path = Path(getenv("SMARTPRINT_DATABASE_PATH") or DEFAULT_DATABASE_PATH).resolve()
    async with configured_processor() as processor:
        await run_in_threadpool(initialize_database, database_path)
        application.state.database_path = database_path
        application.state.receipt_processor = processor
        if TRACE_DIR:
            Path(TRACE_DIR).mkdir(parents=True, exist_ok=True)
            started = getenv("SMARTPRINT_BENCHMARK_SPAWN_NS", "")
            application.state.benchmark_startup_ns = perf_counter_ns() - (int(started) if started.isdecimal() else PROCESS_STARTED_NS)
        yield


app = FastAPI(title="SmartPrint", lifespan=lifespan)
if TRACE_DIR:
    trace_directory = Path(TRACE_DIR).resolve()
    app.add_middleware(ReceiptTraceMiddleware, directory=trace_directory)

    @app.get("/api/benchmark/meta", include_in_schema=False)
    def benchmark_metadata(request: Request) -> dict:
        """Describe the running pipeline without issuing a provider request."""
        variant = getenv("SMARTPRINT_GEMINI_VARIANT", "").strip() or DEFAULT_VARIANT
        models = {"image": gemini_extraction_model()}
        prompts = [COMBINED_PROMPT] if variant == "flash-single" else [EXTRACTION_PROMPT]
        if variant == "flash-two-calls":
            models["classification"] = getenv("SMARTPRINT_GEMINI_CLASSIFICATION_MODEL", "").strip() or DEFAULT_GEMINI_MODEL
            prompts.append(CLASSIFICATION_PROMPT)
        if variant == "flash-decision":
            models["classification"] = DECISION_MODEL
            prompts.append(DECISION_PROMPT_HASH)
        return {"variant": variant, "models": models, "prompt_sha256": fingerprint(prompts),
                "catalog_sha256": fingerprint(CATEGORIES), "runtime_id": RUNTIME_ID,
                "startup_ns": request.app.state.benchmark_startup_ns, "pid": getpid(),
                "commit": getenv("SMARTPRINT_BENCHMARK_COMMIT"),
                "provider": getenv("SMARTPRINT_AI_PROVIDER", "none"),
                "inference": {"stage_timeout_seconds": 30, "temperature": None, "store_interactions": False,
                              "image_normalization": "browser", "image_compression": "browser"}}

    @app.get("/api/benchmark/traces/{correlation}", include_in_schema=False)
    def benchmark_trace(correlation: str) -> FileResponse:
        """Serve a completed timing record addressed by its correlation ID."""
        if not TRACE_ID.fullmatch(correlation):
            raise HTTPException(404)
        path = trace_directory / f"{correlation}.json"
        if not path.is_file():
            raise HTTPException(404)
        return FileResponse(path, media_type="application/json", headers={"Cache-Control": "no-store"})
# Serve the CSS and JavaScript from the same origin as the page and upload API.
app.mount("/static", StaticFiles(directory=WEB_DIR / "static"), name="static")


class PhotoReceipt(BaseModel):
    """Describe a validated photo in the successful upload response.

    Attributes
    ----------
    media_type : str
        Validated HTTP media type, such as ``image/png``.
    size_bytes : int
        Size of the original request body in bytes.
    width : int
        Image width in pixels.
    height : int
        Image height in pixels.
    extraction : Ticket | None
        Purchased item lines returned when an AI provider is enabled.
    receipt_id : int | None
        Local database ID for a saved receipt.
    classification_incomplete : bool | None
        True when classification failed or returned incomplete or invalid entries.
    """

    media_type: str
    size_bytes: int
    width: int
    height: int
    extraction: Ticket | None = None
    receipt_id: int | None = None
    classification_incomplete: bool | None = None


class SavedProduct(ReceiptItem):
    """A stored line with its purchase details and resolved category names."""

    id: str
    category: str | None
    subcategory: str | None
    purchase_date: date | None
    purchase_location: str | None

    @computed_field
    @property
    def name(self) -> str | None:
        """Expose the saved display name under the existing API field."""
        return self.normalized_name


@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    """Serve the upload page at ``GET /`` without taking any parameters.

    Returns
    -------
    FileResponse
        The HTML file rendered by the browser.
    """
    return FileResponse(WEB_DIR / "index.html")


@app.get("/favicon.ico", include_in_schema=False)
def favicon() -> FileResponse:
    """Serve the browser tab icon from the frontend assets."""
    return FileResponse(WEB_DIR / "static" / "favicon.ico", media_type="image/vnd.microsoft.icon")


@app.get("/api/status", include_in_schema=False)
def scanner_status(request: Request, response: Response) -> dict[str, bool]:
    """Report the current extraction mode without making a Gemini request."""
    response.headers["Cache-Control"] = "no-store"
    return {"extraction_enabled": request.app.state.receipt_processor is not None}


@app.get("/api/categories")
def categories() -> list[Category]:
    """Return the catalog used to resolve category labels in the browser."""
    return CATEGORIES


@app.get("/api/products")
def saved_products(request: Request, response: Response) -> list[SavedProduct]:
    """Return the full purchase history with category labels and review information."""
    response.headers["Cache-Control"] = "no-store"
    try:
        rows = list_saved_products(request.app.state.database_path)
    except SQLiteError as error:
        logger.error("Saved product query failed (%s).", type(error).__name__)
        raise HTTPException(500, "No se pudieron cargar los productos guardados.") from error
    return [SavedProduct.model_validate(row) for row in rows]


@app.delete("/api/receipts", status_code=204)
def clear_receipts(request: Request) -> Response:
    """Clear tickets and purchase lines in one transaction and return HTTP 204."""
    try:
        delete_saved_receipts(request.app.state.database_path)
    except SQLiteError as error:
        logger.error("Receipt deletion failed (%s).", type(error).__name__)
        raise HTTPException(500, "No se pudo borrar el historial. Inténtalo de nuevo.") from error
    return Response(status_code=204)


@app.delete("/api/products/{item_id}", status_code=204)
def clear_product(request: Request, item_id: str) -> Response:
    """Delete one purchase line by stable ID and return HTTP 204 if it is already absent."""
    try:
        delete_saved_product(request.app.state.database_path, item_id)
    except SQLiteError as error:
        logger.error("Purchase line deletion failed (%s).", type(error).__name__)
        raise HTTPException(500, "No se pudo borrar el producto. Inténtalo de nuevo.") from error
    return Response(status_code=204)


def read_dimensions(photo: bytearray, media_type: str) -> tuple[int, int]:
    """Decode an uploaded image in memory and enforce the pixel limit.

    Parameters
    ----------
    photo : bytearray
        Raw bytes of the uploaded image.
    media_type : str
        Supported HTTP media type used to select the Pillow decoder.

    Returns
    -------
    tuple[int, int]
        Image width and height in pixels, in that order.

    Raises
    ------
    HTTPException
        HTTP 422 when the image is unreadable, does not match the declared
        format, or exceeds the pixel limit.
    KeyError
        If called directly with a media type outside ``PHOTO_FORMATS``.
    """
    try:
        with Image.open(BytesIO(photo), formats=[PHOTO_FORMATS[media_type]]) as image:
            if image.width * image.height > MAX_PHOTO_PIXELS:
                raise HTTPException(422, "La foto supera los 25 megapíxeles.")
            image.load()
            return image.size
    except Image.DecompressionBombError as error:
        raise HTTPException(422, "La foto supera los 25 megapíxeles.") from error
    except (OSError, SyntaxError, ValueError) as error:
        raise HTTPException(422, "El archivo está dañado o no coincide con su formato.") from error


@app.post("/api/photos", response_model_exclude_unset=True)
async def upload_photo(request: Request) -> PhotoReceipt:
    """Validate a photo and save an extracted ticket when AI is enabled.

    Parameters
    ----------
    request : Request
        Incoming HTTP request. The ``Content-Type`` header declares the image
        format and the request body contains the raw image bytes.

    Returns
    -------
    PhotoReceipt
        Image metadata and any extracted ticket serialized as JSON with HTTP
        200. The server discards the image bytes after the request finishes.

    Raises
    ------
    HTTPException
        HTTP 413 for a body larger than 10 MB, HTTP 415 for a missing or
        unsupported media type, HTTP 422 for an invalid image, HTTP 500 for a
        storage failure, HTTP 502 for an extraction failure, or HTTP 504 when
        extraction times out.
    """
    media_type = request.headers.get("content-type", "").split(";", 1)[0].strip().lower()
    if media_type not in PHOTO_FORMATS:
        raise HTTPException(415, "Selecciona una imagen JPG, PNG o WebP.")

    # Check each chunk before buffering it to enforce the limit even when the
    # client streams the upload without a Content-Length header.
    photo = bytearray()
    with phase("read_upload"):
        async for chunk in request.stream():
            if len(photo) + len(chunk) > MAX_PHOTO_BYTES:
                raise HTTPException(413, "La foto supera el límite de 10 MB.")
            photo.extend(chunk)

    if not photo:
        raise HTTPException(422, "El archivo está vacío.")

    # Decode outside the async event loop so Pillow can run while other requests proceed.
    with phase("image_decode_validation"):
        width, height = await run_in_threadpool(read_dimensions, photo, media_type)
    receipt = PhotoReceipt(media_type=media_type, size_bytes=len(photo), width=width, height=height)
    processor: ReceiptPipeline | None = request.app.state.receipt_processor
    if processor is None:
        return receipt

    try:
        with phase("pipeline"):
            processed = await processor.process(bytes(photo), media_type)
    except TimeoutError as error:
        raise HTTPException(504, "El análisis del ticket tardó demasiado. Inténtalo de nuevo.") from error
    except ReceiptExtractionError as error:
        logger.warning("Receipt extraction failed. %s", error)
        raise HTTPException(502, error.public_message or "No se pudo analizar el ticket. Inténtalo de nuevo.") from error

    ticket = processed.ticket
    receipt.extraction = ticket
    if processed.classification_incomplete:
        receipt.classification_incomplete = True
    if ticket.items:
        try:
            with phase("persistence"):
                receipt.receipt_id = await run_in_threadpool(save_receipt, request.app.state.database_path, ticket)
        except SQLiteError as error:
            logger.error("Receipt database write failed (%s).", type(error).__name__)
            raise HTTPException(500, "No se pudo guardar el ticket.") from error

    return receipt
