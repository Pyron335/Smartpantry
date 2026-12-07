"""Classify purchase lines with OpenAI's native Decisions API."""

from collections.abc import Sequence
import json

from httpx2 import AsyncClient

from benchmark_trace import fingerprint, phase

from ...contracts import Classification, ClassificationProduct, ReceiptExtractionError
from ...prompts import CRITERIA, DECISION_INSTRUCTION, UNKNOWN
from .client import post_openai, read_envelope


DECISION_MODEL = "gpt-6-luna"
MAX_QUESTIONS = 400
CHOICES = [{"value": key, "description": description} for key, description in CRITERIA.items()]
DECISION_PROMPT_HASH = fingerprint([DECISION_INSTRUCTION, CHOICES])


class OpenAIDecisionClassifier:
    def __init__(self, client: AsyncClient, model: str) -> None:
        self._client = client
        self._model = model

    async def classify(self, products: Sequence[ClassificationProduct]) -> list[Classification]:
        named = [product for product in products if product["normalized_name"] is not None]
        results = [Classification(line_id=product["line_id"], subcategory_id=None)
                   for product in products if product["normalized_name"] is None]
        if not named:
            return results
        if len(named) > MAX_QUESTIONS or not 2 <= len(CHOICES) <= 255:
            raise ReceiptExtractionError("OpenAI Decisions exceeds the question or option limit.")

        questions = {f"line_{product['line_id']}": product["line_id"] for product in named}
        response, call = await post_openai(
            self._client, "decisions", stage="classification", input_kind="text", prompt_hash=DECISION_PROMPT_HASH,
            payload={
                "model": self._model,
                "input": json.dumps({"products": named}, ensure_ascii=False, separators=(",", ":")),
                "questions": [{"type": "choice", "name": name, "choices": CHOICES,
                               "instructions": DECISION_INSTRUCTION.format(line_id=line_id)}
                              for name, line_id in questions.items()],
            },
        )
        with phase("json_validation", stage="classification") as validation:
            envelope = read_envelope(response, call, validation)
            answers = envelope.get("answers")
            if not isinstance(answers, list):
                raise ReceiptExtractionError("OpenAI Decisions returned an invalid answers array.")

            seen, assigned = set(), {}
            for answer in answers:
                name = answer.get("name") if isinstance(answer, dict) else None
                if not isinstance(name, str) or name not in questions:
                    raise ReceiptExtractionError("OpenAI Decisions returned an answer for an unknown line.")
                if name in seen:
                    assigned.pop(name, None)
                    continue
                seen.add(name)
                choice = answer.get("choice")
                if answer.get("type") == "choice" and isinstance(choice, str) and choice in CRITERIA:
                    assigned[name] = None if choice == UNKNOWN else int(choice)

            results.extend(Classification(line_id=questions[name], subcategory_id=subcategory)
                           for name, subcategory in assigned.items())
            validation["schema_valid"] = len(results) == len(products)
            return results
