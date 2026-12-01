"""Serve the upload page and extract structured receipt data from photos."""

import logging
from asyncio import timeout
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from io import BytesIO
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image
from pydantic import BaseModel

from ai import configured_extractor
from ai.contracts import ReceiptExtractionError, ReceiptExtractor, TicketV3


# Resolve frontend files relative to this module so their location is independent
# of the server's working directory.
WEB_DIR = Path(__file__).resolve().parent / "web"

# Bound the upload in bytes and the decoded image in pixels. The format map ties
# the HTTP media type to the Pillow decoder that is allowed to open the upload.
MAX_PHOTO_BYTES = 10_000_000
MAX_PHOTO_PIXELS = 25_000_000
PHOTO_FORMATS = {"image/jpeg": "JPEG", "image/png": "PNG", "image/webp": "WEBP"}
EXTRACTION_TIMEOUT_SECONDS = 30
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(application: FastAPI) -> AsyncIterator[None]:
    """Provide one shared extractor to the application for its lifetime.

    Parameters
    ----------
    application : FastAPI
        Application whose state holds the configured extractor.

    Yields
    ------
    None
        Lets FastAPI serve requests until shutdown closes the adapter.
    """
    async with configured_extractor() as extractor:
        application.state.receipt_extractor = extractor
        yield


app = FastAPI(title="SmartPrint", lifespan=lifespan)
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
    extraction : TicketV3 | None
        Purchased item lines returned when an AI provider is enabled.
    """

    media_type: str
    size_bytes: int
    width: int
    height: int
    extraction: TicketV3 | None = None


@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    """Serve the upload page at ``GET /`` without taking any parameters.

    Returns
    -------
    FileResponse
        The HTML file rendered by the browser.
    """
    return FileResponse(WEB_DIR / "index.html")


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
    """Validate a photo and extract purchased item lines when AI is enabled.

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
        unsupported media type, HTTP 422 for an invalid image, HTTP 502 for an
        extraction failure, or HTTP 504 when extraction times out.
    """
    media_type = request.headers.get("content-type", "").split(";", 1)[0].strip().lower()
    if media_type not in PHOTO_FORMATS:
        raise HTTPException(415, "Selecciona una imagen JPG, PNG o WebP.")

    # Check each chunk before buffering it to enforce the limit even when the
    # client streams the upload without a Content-Length header.
    photo = bytearray()
    async for chunk in request.stream():
        if len(photo) + len(chunk) > MAX_PHOTO_BYTES:
            raise HTTPException(413, "La foto supera el límite de 10 MB.")
        photo.extend(chunk)

    if not photo:
        raise HTTPException(422, "El archivo está vacío.")

    # Decode outside the async event loop so Pillow can run while other requests proceed.
    width, height = await run_in_threadpool(read_dimensions, photo, media_type)
    receipt = PhotoReceipt(media_type=media_type, size_bytes=len(photo), width=width, height=height)
    extractor: ReceiptExtractor | None = request.app.state.receipt_extractor
    if extractor is None:
        return receipt

    try:
        async with timeout(EXTRACTION_TIMEOUT_SECONDS):
            receipt.extraction = await extractor.extract(bytes(photo), media_type)
    except TimeoutError as error:
        raise HTTPException(504, "El análisis del ticket tardó demasiado. Inténtalo de nuevo.") from error
    except ReceiptExtractionError as error:
        logger.warning("Receipt extraction failed. %s", error)
        raise HTTPException(502, "No se pudo analizar el ticket. Inténtalo de nuevo.") from error

    return receipt
