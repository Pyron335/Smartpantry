"""Start SmartPrint locally with Gemini credentials in the server process."""

from argparse import ArgumentParser
from asyncio import run
from getpass import GetPassWarning, getpass
from io import BytesIO
from os import environ
from warnings import catch_warnings, simplefilter

from httpx2 import HTTPStatusError, RequestError
from PIL import Image
import uvicorn

from ai.contracts import ReceiptExtractionError
from ai.providers.google.config import gemini_extraction_model
from ai.providers.google.gemini import GeminiReceiptExtractor, open_gemini_client


def _show_upstream_error(error: HTTPStatusError, api_key: str) -> None:
    """Print a bounded diagnostic message with the configured API key redacted."""
    print(f"Gemini devolvió HTTP {error.response.status_code}.")
    try:
        message = error.response.json()["error"]["message"]
    except (ValueError, KeyError, TypeError):
        return
    if isinstance(message, str):
        safe_message = " ".join(message.replace(api_key, "[clave oculta]").split())
        print(safe_message[:600])


async def diagnose_gemini(api_key: str) -> bool:
    """Check model access and run visual extraction on a synthetic blank JPEG."""
    model = gemini_extraction_model()
    async with open_gemini_client(api_key) as client:
        try:
            response = await client.get(f"models/{model.removeprefix('models/')}")
            response.raise_for_status()
        except HTTPStatusError as error:
            print("Falló la consulta de acceso al modelo.")
            _show_upstream_error(error, api_key)
            return False
        except RequestError:
            print("No se pudo contactar con Gemini para consultar el modelo.")
            return False

        print("Gemini reconoce la clave y el modelo configurado.")
        with BytesIO() as buffer:
            Image.new("RGB", (320, 480), "white").save(buffer, "JPEG")
            sample = buffer.getvalue()
        try:
            await GeminiReceiptExtractor(client, model).extract(sample, "image/jpeg")
        except ReceiptExtractionError as error:
            print("Falló la extracción con la imagen sintética.")
            if isinstance(error.__cause__, HTTPStatusError):
                _show_upstream_error(error.__cause__, api_key)
            else:
                print(error.public_message or str(error))
            return False
        except TimeoutError:
            print("Gemini tardó demasiado al extraer la imagen sintética.")
            return False

    print("Extracción de prueba correcta.")
    return True


def main() -> None:
    """Read the key securely and launch the app or run the requested diagnostic.

    Raises
    ------
    SystemExit
        When diagnostics finish, the user cancels, or hidden terminal input fails.
    """
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--diagnostico", action="store_true", help="Prueba Gemini con una imagen sintética.")
    args = parser.parse_args()
    key = environ.get("GEMINI_API_KEY", "").strip()
    if not key:
        try:
            with catch_warnings():
                simplefilter("error", GetPassWarning)
                key = getpass("Clave de Gemini (entrada oculta): ").strip()
        except (EOFError, GetPassWarning):
            raise SystemExit("Abre PowerShell para introducir la clave con la entrada oculta.") from None
        except KeyboardInterrupt:
            raise SystemExit("Arranque cancelado.") from None

    if not key:
        raise SystemExit("Introduce una clave de Gemini para arrancar SmartPrint.")

    if args.diagnostico:
        raise SystemExit(0 if run(diagnose_gemini(key)) else 1)

    environ["GEMINI_API_KEY"] = key
    environ["SMARTPRINT_AI_PROVIDER"] = "gemini"
    uvicorn.run("app:app", host="127.0.0.1", port=8000)


if __name__ == "__main__":
    main()
