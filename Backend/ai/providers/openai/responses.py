"""Extract receipts and classify product names using OpenAI Responses."""

from base64 import b64encode
from collections.abc import Sequence
import json

from httpx2 import AsyncClient
from pydantic import BaseModel, ValidationError

from benchmark_trace import fingerprint, image_input, phase

from ...contracts import (
    Classification, ClassificationBatch, ClassificationProduct, ExtractedReceipt, ReceiptExtractionError, Ticket,
)
from ...prompts import CLASSIFICATION_PROMPT, COMBINED_PROMPT, EXTRACTION_PROMPT, RECEIPT_IMAGE_INSTRUCTION
from .client import post_openai, read_envelope


def receipt_image(image: bytes, media_type: str) -> list:
    with phase("image_base64_encoding"):
        image_input(image, media_type)
        return [{"role": "user", "content": [
            {"type": "input_text", "text": RECEIPT_IMAGE_INSTRUCTION},
            {"type": "input_image", "image_url": f"data:{media_type};base64,{b64encode(image).decode('ascii')}",
             "detail": "auto"},
        ]}]


def output_text(envelope: dict) -> str:
    if envelope.get("status") != "completed" or not isinstance(envelope.get("output"), list):
        raise ReceiptExtractionError("OpenAI did not complete the structured response.")
    parts = []
    for item in envelope["output"]:
        if not isinstance(item, dict):
            raise ReceiptExtractionError("OpenAI returned an invalid response item.")
        if item.get("type") != "message":
            continue
        if item.get("status") == "incomplete" or not isinstance(item.get("content"), list):
            raise ReceiptExtractionError("OpenAI returned an incomplete or invalid message.")
        for part in item["content"]:
            if not isinstance(part, dict):
                raise ReceiptExtractionError("OpenAI returned invalid message content.")
            if part.get("type") == "refusal":
                raise ReceiptExtractionError("OpenAI declined the receipt request.")
            if part.get("type") == "output_text" and isinstance(part.get("text"), str):
                parts.append(part["text"])
    if not parts:
        raise ReceiptExtractionError("OpenAI returned no structured text.")
    return "".join(parts)


async def structured_response[Output: BaseModel](
    client: AsyncClient, model: str, instructions: str, content: str | list, output_model: type[Output], stage: str,
) -> Output:
    # The receipt contracts already declare closed objects and require nullable fields.
    response_format = {"type": "json_schema", "name": output_model.__name__, "strict": True,
                       "schema": output_model.model_json_schema(mode="validation")}
    response, call = await post_openai(
        client, "responses", stage=stage, input_kind="text" if isinstance(content, str) else "image",
        prompt_hash=fingerprint([instructions, response_format]),
        payload={"model": model, "instructions": instructions, "input": content, "store": False,
                 "text": {"format": response_format}},
    )
    with phase("json_validation", stage=stage) as validation:
        envelope = read_envelope(response, call, validation)
        text = output_text(envelope)
        try:
            result = output_model.model_validate_json(text, strict=True)
        except ValidationError as error:
            validation["json_valid"] = all(issue["type"] != "json_invalid" for issue in error.errors())
            raise ReceiptExtractionError("OpenAI returned data outside the receipt schema.") from error
        validation["schema_valid"] = True
        return result


class OpenAIResponses:
    """Provide visual and structured text adapter methods over the same endpoint."""

    def __init__(self, client: AsyncClient, model: str) -> None:
        self._client = client
        self._model = model

    async def extract_ticket(self, image: bytes, media_type: str) -> Ticket:
        return await structured_response(self._client, self._model, COMBINED_PROMPT,
                                         receipt_image(image, media_type), Ticket, "combined")

    async def extract(self, image: bytes, media_type: str) -> ExtractedReceipt:
        return await structured_response(self._client, self._model, EXTRACTION_PROMPT,
                                         receipt_image(image, media_type), ExtractedReceipt, "extraction")

    async def classify(self, products: Sequence[ClassificationProduct]) -> list[Classification]:
        content = json.dumps({"products": list(products)}, ensure_ascii=False, separators=(",", ":"))
        batch = await structured_response(self._client, self._model, CLASSIFICATION_PROMPT, content,
                                          ClassificationBatch, "classification")
        return batch.classifications
