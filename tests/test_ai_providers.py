"""Check strategy composition without using provider SDKs or network calls."""

import asyncio
from contextlib import asynccontextmanager

import pytest

from ai import configured_profile, open_runtime
from ai.contracts import Classification, ExtractedReceipt, Ticket
from ai.providers.google import GoogleProvider
from ai_settings import AIProfile, ModelBinding


class FakeProvider:
    def __init__(self, name, events):
        self.name = name
        self.events = events

    def validate(self, stage, model):
        self.events.append(("validate", self.name, stage, model))

    def prompt_signature(self, stage):
        return f"{self.name}/{stage}"

    def inference(self, stage):
        return {}

    @asynccontextmanager
    async def open(self):
        self.events.append(("open", self.name))
        try:
            yield self
        finally:
            self.events.append(("close", self.name))

    def combined_extractor(self, model):
        self.events.append(("adapter", self.name, "combined", model))
        return self

    def extractor(self, model):
        self.events.append(("adapter", self.name, "extraction", model))
        return self

    def structured_classifier(self, model):
        self.events.append(("adapter", self.name, "structured_classification", model))
        return self

    def choice_classifier(self, model):
        self.events.append(("adapter", self.name, "choice_classification", model))
        return self

    async def extract_ticket(self, image, media_type):
        receipt = await self.extract(image, media_type)
        values = receipt.model_dump()
        values["items"][0]["subcategory_id"] = 72
        return Ticket.model_validate(values)

    async def extract(self, image, media_type):
        assert image == b"receipt" and media_type == "image/png"
        return ExtractedReceipt.model_validate({
            "purchase_date": None, "purchase_location": "Example market",
            "items": [{"normalized_name": "Leche", "quantity": 1, "weight_kg": None, "line_total": 1.10}],
        })

    async def classify(self, products):
        assert products == [{"line_id": 0, "normalized_name": "Leche"}]
        return [Classification(line_id=0, subcategory_id=72)]


@pytest.mark.parametrize(("strategy", "classifier", "stage"), [
    ("combined", None, None),
    ("split_structured", "xai", "structured_classification"),
    ("split_choice", "anthropic", "choice_classification"),
    ("split_structured", "google", "structured_classification"),
])
def test_strategy_composes_providers_per_stage(strategy, classifier, stage):
    profile = AIProfile(
        strategy=strategy,
        image=ModelBinding(provider="google", model="vision"),
        classification=ModelBinding(provider=classifier, model="text") if classifier else None,
    )
    events = []
    adapters = {name: FakeProvider(name, events) for name in ("google", "anthropic", "xai")}

    async def run():
        async with open_runtime(profile, adapters) as runtime:
            result = await runtime.processor.process(b"receipt", "image/png")
            assert result.ticket.items[0].subcategory_id == 72
            assert not result.classification_incomplete
            assert runtime.metadata["profile"] == profile.model_dump()
            assert runtime.metadata["provider"] == ("mixed" if classifier not in {None, "google"} else "google")

    asyncio.run(run())
    assert events.count(("open", "google")) == events.count(("close", "google")) == 1
    if classifier:
        assert ("adapter", classifier, stage, "text") in events
    assert sum(entry[0] == "open" for entry in events) == (2 if classifier not in {None, "google"} else 1)


def test_missing_adapter_and_incompatible_google_model_fail_before_open():
    profile = AIProfile(strategy="split_choice", image=ModelBinding(provider="google", model="vision"),
                        classification=ModelBinding(provider="openai", model="selector"))
    events = []

    async def run():
        with pytest.raises(ValueError, match="openai.*no installed adapter"):
            async with open_runtime(profile, {"google": FakeProvider("google", events)}):
                pytest.fail("A runtime opened with an unavailable adapter")
        incompatible = profile.model_copy(update={"classification": ModelBinding(provider="google", model="text")})
        with pytest.raises(ValueError, match="requires gemini-decision-1"):
            async with open_runtime(incompatible, {"google": GoogleProvider()}):
                pytest.fail("An incompatible model was accepted")

    asyncio.run(run())
    assert all(event[0] == "validate" for event in events)


def test_explicit_profile_takes_precedence_over_legacy_settings(monkeypatch):
    monkeypatch.setenv("SMARTPRINT_AI_PROVIDER", "gemini")
    monkeypatch.setenv("SMARTPRINT_GEMINI_VARIANT", "flash-decision")
    monkeypatch.setenv("SMARTPRINT_GEMINI_EXTRACTION_MODEL", "legacy-vision")
    monkeypatch.delenv("SMARTPRINT_AI_PROFILE", raising=False)
    legacy, name = configured_profile()
    assert name == "flash-decision"
    assert legacy.image.model == "legacy-vision"
    assert legacy.classification.model == "gemini-decision-1"

    explicit = AIProfile(strategy="combined", image=ModelBinding(provider="google", model="profile-vision"))
    monkeypatch.setenv("SMARTPRINT_AI_PROFILE", explicit.model_dump_json())
    assert configured_profile() == (explicit, None)
