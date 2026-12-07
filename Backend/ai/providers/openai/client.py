"""HTTP and usage handling shared by the OpenAI endpoints."""

from contextlib import asynccontextmanager
from os import getenv

from httpx2 import AsyncClient, HTTPStatusError, RequestError, Response, TimeoutException

from benchmark_trace import provider_post

from ...contracts import ReceiptExtractionError


@asynccontextmanager
async def open_openai_client():
    key = getenv("OPENAI_API_KEY", "").strip()
    if not key:
        raise RuntimeError("OPENAI_API_KEY is missing from this process.")
    async with AsyncClient(base_url="https://api.openai.com/v1/", headers={"Authorization": f"Bearer {key}"},
                           timeout=30.0) as client:
        yield client


async def post_openai(client: AsyncClient, endpoint: str, *, payload: dict, stage: str,
                      input_kind: str, prompt_hash: str) -> tuple[Response, dict | None]:
    try:
        response, call = await provider_post(
            client, endpoint, payload=payload, provider="openai", model=payload["model"], stage=stage,
            input_kind=input_kind, prompt_hash=prompt_hash,
        )
        response.raise_for_status()
    except TimeoutException as error:
        raise TimeoutError("OpenAI request timed out.") from error
    except HTTPStatusError as error:
        status = error.response.status_code
        messages = {
            401: "OpenAI rechazó la clave API.",
            403: "OpenAI denegó el acceso al recurso.",
            404: "OpenAI no encontró el modelo o recurso configurado.",
            429: "OpenAI alcanzó un límite de uso. Revisa la cuota del proyecto.",
        }
        raise ReceiptExtractionError(
            f"OpenAI {endpoint} request failed (HTTP {status}).",
            public_message=messages.get(status, "OpenAI no pudo completar la solicitud del ticket."),
        ) from error
    except RequestError as error:
        raise ReceiptExtractionError("OpenAI connection failed.",
                                     public_message="SmartPrint no pudo conectar con OpenAI.") from error
    return response, call


def read_envelope(response: Response, call: dict | None, validation: dict) -> dict:
    validation.update(json_valid=False, schema_valid=False)
    try:
        envelope = response.json()
    except ValueError as error:
        raise ReceiptExtractionError("OpenAI returned malformed JSON.") from error
    validation["json_valid"] = True
    if not isinstance(envelope, dict):
        raise ReceiptExtractionError("OpenAI returned an invalid response envelope.")
    if call is not None:
        record_usage(call, envelope)
    return envelope


def record_usage(call: dict, envelope: dict) -> None:
    if isinstance(envelope.get("model"), str):
        call["reported_model"] = envelope["model"]
    usage = envelope.get("usage")
    if not isinstance(usage, dict):
        return
    input_details = usage.get("input_tokens_details")
    output_details = usage.get("output_tokens_details")
    normalized = {
        "total_input_tokens": usage.get("input_tokens"),
        "total_output_tokens": usage.get("output_tokens"),
        "total_cached_tokens": input_details.get("cached_tokens") if isinstance(input_details, dict) else None,
        "cache_write_tokens": input_details.get("cache_write_tokens") if isinstance(input_details, dict) else None,
        "total_thought_tokens": output_details.get("reasoning_tokens") if isinstance(output_details, dict) else None,
    }
    call["usage"] = {key: value for key, value in normalized.items() if type(value) is int and value >= 0}
