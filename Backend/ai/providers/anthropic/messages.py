"""Receipt extraction and taxonomy classification with Claude Messages."""

from base64 import b64encode
from collections.abc import Sequence
import json
from typing import Annotated

from httpx2 import AsyncClient
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from benchmark_trace import fingerprint, image_input, phase
from catalog import SUBCATEGORY_IDS

from ...contracts import (
    Classification, ClassificationBatch, ClassificationProduct, ExtractedReceipt, ReceiptExtractionError, Ticket,
)
from ...prompts import CLASSIFICATION_PROMPT, COMBINED_PROMPT, EXTRACTION_PROMPT, RECEIPT_IMAGE_INSTRUCTION
from .client import post_message, record_usage


MAX_OUTPUT_TOKENS = 16_384
MAX_BASE64_IMAGE_BYTES = 10_000_000


class EnumClassification(Classification):
    subcategory_id: Annotated[int, Field(json_schema_extra={"enum": sorted(SUBCATEGORY_IDS)})] | None

    @field_validator("subcategory_id")
    @classmethod
    def validate_choice(cls, value: int | None) -> int | None:
        if value is not None and value not in SUBCATEGORY_IDS:
            raise ValueError("Expected a catalog subcategory or null.")
        return value


class EnumClassificationBatch(BaseModel):
    model_config = ConfigDict(extra="forbid")

    classifications: list[EnumClassification]


def claude_schema(schema: dict) -> dict:
    """Describe constraints unsupported on the wire and retain local Pydantic validation."""
    supported = schema.copy()
    constraints = {
        key: supported.pop(key) for key in ("minimum", "maximum", "minLength", "maxLength") if key in supported
    }
    if constraints:
        label = " ".join(f"{key}: {value}." for key, value in constraints.items())
        supported["description"] = f"{supported.get('description', '')} {label}".strip()
    for key in ("properties", "$defs"):
        if key in supported:
            supported[key] = {name: claude_schema(node) for name, node in supported[key].items()}
    if "items" in supported:
        supported["items"] = claude_schema(supported["items"])
    if "anyOf" in supported:
        supported["anyOf"] = [claude_schema(node) for node in supported["anyOf"]]
    return supported


def message_format(model: type[BaseModel]) -> dict:
    return {"type": "json_schema", "schema": claude_schema(model.model_json_schema(mode="validation"))}


def receipt_image(image: bytes, media_type: str) -> list:
    if 4 * ((len(image) + 2) // 3) > MAX_BASE64_IMAGE_BYTES:
        raise ReceiptExtractionError("Image exceeds Claude's base64 image size limit.",
                                     public_message="La imagen supera el tamaño admitido por Claude.")
    with phase("image_base64_encoding"):
        image_input(image, media_type)
        return [
            {"type": "text", "text": RECEIPT_IMAGE_INSTRUCTION},
            {"type": "image", "source": {"type": "base64", "media_type": media_type,
                                        "data": b64encode(image).decode("ascii")}},
        ]


def message_text(envelope: dict) -> str:
    if envelope.get("stop_reason") != "end_turn" or not isinstance(envelope.get("content"), list):
        raise ReceiptExtractionError("Claude did not complete the structured response.")
    parts = []
    for block in envelope["content"]:
        if not isinstance(block, dict):
            raise ReceiptExtractionError("Claude returned an invalid content block.")
        if block.get("type") == "text" and isinstance(block.get("text"), str):
            parts.append(block["text"])
    if not parts:
        raise ReceiptExtractionError("Claude returned no structured text.")
    return "".join(parts)


async def structured_message[Output: BaseModel](
    client: AsyncClient, model: str, instructions: str, content: str | list, output_model: type[Output], stage: str,
) -> Output:
    response_format = message_format(output_model)
    response, call = await post_message(
        client, stage=stage, input_kind="text" if isinstance(content, str) else "image",
        prompt_hash=fingerprint([instructions, response_format]),
        payload={"model": model, "max_tokens": MAX_OUTPUT_TOKENS, "system": instructions,
                 "messages": [{"role": "user", "content": content}], "output_config": {"format": response_format}},
    )
    with phase("json_validation", stage=stage, json_valid=False, schema_valid=False) as validation:
        try:
            envelope = response.json()
        except ValueError as error:
            raise ReceiptExtractionError("Claude returned malformed JSON.") from error
        if not isinstance(envelope, dict):
            raise ReceiptExtractionError("Claude returned an invalid message envelope.")
        record_usage(call, envelope)
        text = message_text(envelope)
        try:
            result = output_model.model_validate_json(text, strict=True)
        except ValidationError as error:
            validation["json_valid"] = all(issue["type"] != "json_invalid" for issue in error.errors())
            raise ReceiptExtractionError("Claude returned data outside the receipt schema.") from error
        validation.update(json_valid=True, schema_valid=True)
        return result


class ClaudeMessages:
    """Use the same Messages transport for every supported stage and model."""

    def __init__(self, client: AsyncClient, model: str,
                 classification_format: type[ClassificationBatch | EnumClassificationBatch] = ClassificationBatch) -> None:
        self._client = client
        self._model = model
        self._classification_format = classification_format

    async def extract_ticket(self, image: bytes, media_type: str) -> Ticket:
        return await structured_message(self._client, self._model, COMBINED_PROMPT,
                                      receipt_image(image, media_type), Ticket, "combined")

    async def extract(self, image: bytes, media_type: str) -> ExtractedReceipt:
        return await structured_message(self._client, self._model, EXTRACTION_PROMPT,
                                      receipt_image(image, media_type), ExtractedReceipt, "extraction")

    async def classify(self, products: Sequence[ClassificationProduct]) -> list[Classification]:
        content = json.dumps({"products": list(products)}, ensure_ascii=False, separators=(",", ":"))
        batch = await structured_message(self._client, self._model, CLASSIFICATION_PROMPT, content,
                                       self._classification_format, "classification")
        return list(batch.classifications)
