"""Claude Messages HTTP transport and normalized usage telemetry."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from os import getenv

from httpx2 import AsyncClient, HTTPStatusError, RequestError, Response, TimeoutException

from benchmark_trace import provider_post

from ...contracts import ReceiptExtractionError


API_VERSION = "2026-10-21"


@asynccontextmanager
async def open_anthropic_client() -> AsyncIterator[AsyncClient]:
    key = getenv("ANTHROPIC_API_KEY", "").strip()
    if not key:
        raise RuntimeError("ANTHROPIC_API_KEY is missing from this process.")
    headers = {"Authorization": f"Bearer {key}", "anthropic-version": API_VERSION}
    async with AsyncClient(base_url="https://api.anthropic.com/v1/", headers=headers, timeout=30.0) as client:
        yield client


async def post_message(client: AsyncClient, *, payload: dict, stage: str, input_kind: str,
                       prompt_hash: str) -> tuple[Response, dict | None]:
    try:
        response, call = await provider_post(
            client, "messages", payload=payload, provider="anthropic", model=payload["model"], stage=stage,
            input_kind=input_kind, prompt_hash=prompt_hash,
        )
        response.raise_for_status()
    except TimeoutException as error:
        raise TimeoutError("Claude request timed out.") from error
    except HTTPStatusError as error:
        status = error.response.status_code
        messages = {
            401: "Anthropic rechazó la clave API.",
            403: "Anthropic denegó el acceso al recurso.",
            404: "Anthropic no encontró el modelo o recurso configurado.",
            429: "Anthropic alcanzó un límite de uso. Revisa la cuota del proyecto.",
        }
        raise ReceiptExtractionError(
            f"Claude Messages request failed (HTTP {status}).",
            public_message=messages.get(status, "Claude no pudo completar la solicitud del ticket."),
        ) from error
    except RequestError as error:
        raise ReceiptExtractionError("Claude connection failed.",
                                     public_message="SmartPrint no pudo conectar con Anthropic.") from error
    return response, call


def record_usage(call: dict | None, envelope: dict) -> None:
    if call is None:
        return
    if isinstance(envelope.get("model"), str):
        call["reported_model"] = envelope["model"]
    usage = envelope.get("usage")
    if not isinstance(usage, dict):
        return
    cache_creation = usage.get("cache_creation")
    fields = {
        "uncached_input_tokens": usage.get("input_tokens"),
        "total_cached_tokens": usage.get("cache_read_input_tokens"),
        "cache_write_tokens": usage.get("cache_creation_input_tokens"),
        "cache_write_extended_tokens": (cache_creation.get("ephemeral_1h_input_tokens")
                                        if isinstance(cache_creation, dict) else None),
        "total_output_tokens": usage.get("output_tokens"),
    }
    details = usage.get("output_tokens_details")
    if isinstance(details, dict):
        fields["total_thought_tokens"] = details.get("thinking_tokens")
    tokens = {name: count for name, count in fields.items() if type(count) is int and count >= 0}
    input_fields = ("uncached_input_tokens", "total_cached_tokens", "cache_write_tokens")
    if all(name in tokens for name in input_fields):
        tokens["total_input_tokens"] = sum(tokens[name] for name in input_fields)
    call["usage"] = tokens
