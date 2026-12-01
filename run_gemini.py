"""Start SmartPrint locally with Gemini credentials in the server process."""

from getpass import GetPassWarning, getpass
from os import environ
from warnings import catch_warnings, simplefilter

import uvicorn


def main() -> None:
    """Use the configured key or prompt for it, then run local SmartPrint.

    Raises
    ------
    SystemExit
        If the user cancels or the terminal cannot accept hidden input.
    """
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

    environ["GEMINI_API_KEY"] = key
    environ["SMARTPRINT_AI_PROVIDER"] = "gemini"
    uvicorn.run("app:app", host="127.0.0.1", port=8000)


if __name__ == "__main__":
    main()
