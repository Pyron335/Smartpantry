"""Compose provider-independent receipt strategies from a startup profile."""

from collections.abc import AsyncIterator, Mapping
from contextlib import AsyncExitStack, asynccontextmanager
from dataclasses import dataclass
from os import getenv

from ai_settings import AIProfile, ProviderName
from benchmark_trace import fingerprint

from .processor import CombinedReceiptProcessor, ReceiptPipeline, ReceiptProcessor, STAGE_TIMEOUT_SECONDS
from .provider import Provider
from .providers.anthropic import AnthropicProvider
from .providers.google import GoogleProvider
from .providers.google.config import legacy_google_profile
from .providers.openai import OpenAIProvider


PROVIDERS: Mapping[ProviderName, Provider] = {"google": GoogleProvider(), "openai": OpenAIProvider(), "anthropic": AnthropicProvider()}


@dataclass(frozen=True)
class ReceiptRuntime:
    processor: ReceiptPipeline | None
    metadata: dict


def configured_profile() -> tuple[AIProfile | None, str | None]:
    """Resolve explicit per-stage selection, falling back to existing Gemini settings."""
    if raw := getenv("SMARTPRINT_AI_PROFILE", "").strip():
        return AIProfile.model_validate_json(raw), None
    provider = getenv("SMARTPRINT_AI_PROVIDER", "none").strip().lower()
    if provider == "none":
        return None, None
    if provider not in {"gemini", "google"}:
        raise ValueError("Set SMARTPRINT_AI_PROFILE to select a provider and model by stage.")
    return legacy_google_profile()


@asynccontextmanager
async def open_runtime(profile: AIProfile, providers: Mapping[ProviderName, Provider],
                       legacy_variant: str | None = None) -> AsyncIterator[ReceiptRuntime]:
    """Check all stage bindings before opening one session per selected provider."""
    stages = profile.stages()
    adapters = {}
    for stage, binding in stages.items():
        adapter = providers.get(binding.provider)
        if adapter is None:
            raise ValueError(f"Provider {binding.provider!r} has no installed adapter.")
        adapter.validate(stage, binding.model)
        adapters[binding.provider] = adapter

    metadata: dict = {
        "variant": legacy_variant or profile.strategy,
        "provider": "gemini" if legacy_variant else profile.provider(),
        "models": profile.models(),
        "prompt_sha256": fingerprint([adapters[binding.provider].prompt_signature(stage)
                                     for stage, binding in stages.items()]),
        "inference": {"stage_timeout_seconds": STAGE_TIMEOUT_SECONDS,
                      "image_normalization": "browser", "image_compression": "browser"},
    }
    if legacy_variant:
        metadata["inference"].update(temperature=None, store_interactions=False)
    else:
        metadata["profile"] = profile.model_dump(mode="json")
        metadata["inference"]["stages"] = {
            stage: adapters[binding.provider].inference(stage) for stage, binding in stages.items()
        }

    async with AsyncExitStack() as stack:
        sessions = {name: await stack.enter_async_context(adapter.open()) for name, adapter in adapters.items()}
        image = sessions[profile.image.provider]
        classifier = profile.classification
        if classifier is None:
            processor = CombinedReceiptProcessor(image.combined_extractor(profile.image.model))
        else:
            session = sessions[classifier.provider]
            classify = (session.structured_classifier if profile.strategy == "split_structured"
                        else session.choice_classifier)
            processor = ReceiptProcessor(image.extractor(profile.image.model), classify(classifier.model))
        yield ReceiptRuntime(processor, metadata)


@asynccontextmanager
async def configured_runtime() -> AsyncIterator[ReceiptRuntime]:
    profile, legacy_variant = configured_profile()
    if profile is None:
        yield ReceiptRuntime(None, {"variant": "none", "provider": "none", "models": {},
                                    "prompt_sha256": fingerprint([]), "inference": {}})
        return
    async with open_runtime(profile, PROVIDERS, legacy_variant) as runtime:
        yield runtime
