"""Resolve backward-compatible Google model and strategy settings."""

from os import getenv

from ai_settings import AIProfile, ModelBinding, Strategy

from .decision import DECISION_MODEL


DEFAULT_VARIANT = "flash-two-calls"
DEFAULT_GEMINI_MODEL = "gemini-3.1-flash-lite"
LEGACY_STRATEGIES: dict[str, Strategy] = {
    "flash-single": "combined",
    "flash-two-calls": "split_structured",
    "flash-decision": "split_choice",
}


def gemini_extraction_model() -> str:
    """Resolve the legacy Gemini extraction model settings."""
    return (
        getenv("SMARTPRINT_GEMINI_EXTRACTION_MODEL", "").strip()
        or getenv("SMARTPRINT_GEMINI_MODEL", "").strip()
        or DEFAULT_GEMINI_MODEL
    )


def legacy_google_profile() -> tuple[AIProfile, str]:
    """Preserve the model overrides and branch aliases used by existing launchers."""
    variant = getenv("SMARTPRINT_GEMINI_VARIANT", "").strip() or DEFAULT_VARIANT
    if variant not in LEGACY_STRATEGIES:
        raise ValueError(f"Unknown Gemini pipeline {variant!r}. Expected one of {', '.join(LEGACY_STRATEGIES)}.")
    strategy = LEGACY_STRATEGIES[variant]
    classifier = None
    if strategy != "combined":
        model = (DECISION_MODEL if strategy == "split_choice" else
                 getenv("SMARTPRINT_GEMINI_CLASSIFICATION_MODEL", "").strip() or DEFAULT_GEMINI_MODEL)
        classifier = ModelBinding(provider="google", model=model)
    return AIProfile(strategy=strategy, image=ModelBinding(provider="google", model=gemini_extraction_model()),
                     classification=classifier), variant
