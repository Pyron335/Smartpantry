"""Verify profile launch, provenance checks, and provider-scoped cost planning."""

from pathlib import Path

from Backend.ai_settings import AIProfile
from benchmarks.adapters import validate_provider_trace
from benchmarks.contracts import Architecture
from benchmarks.cost import calculate, estimate
from benchmarks.runner import pricing_at
from benchmarks.services import service_environment


def test_profile_drives_launch_validation_and_cost_budget(tmp_path):
    profile = AIProfile.model_validate({
        "strategy": "split_structured",
        "image": {"provider": "google", "model": "gemini-3.1-flash-lite"},
        "classification": {"provider": "xai", "model": "gemini-3.1-flash-lite"},
    })
    spec = Architecture(branch="integration", worktree=tmp_path, base_url="http://127.0.0.1:8000", profile=profile)
    env = service_environment(spec, {"SMARTPRINT_GEMINI_VARIANT": "flash-single", "SMARTPRINT_AI_PROVIDER": "gemini",
                                     "SMARTPRINT_AI_PROFILE": "old-profile", "GEMINI_API_KEY": "test-key"})
    assert AIProfile.model_validate_json(env["SMARTPRINT_AI_PROFILE"]) == profile
    assert "SMARTPRINT_AI_PROVIDER" not in env and "SMARTPRINT_GEMINI_VARIANT" not in env
    assert env["GEMINI_API_KEY"] == "test-key"
    assert spec.call_budget() == {"google/gemini-3.1-flash-lite": 1, "xai/gemini-3.1-flash-lite": 1}
    trace = {"spans": [
        {"name": "provider", "attributes": {"stage": "extraction", "provider": "google", "model": profile.image.model}},
        {"name": "provider", "attributes": {"stage": "classification", "provider": "xai",
                                          "model": profile.classification.model}},
    ]}
    assert validate_provider_trace(trace, spec)
    trace["spans"][1]["attributes"]["provider"] = "google"
    assert not validate_provider_trace(trace, spec)

    pricing = pricing_at(Path(__file__).resolve().parents[2] / "prices.yaml")
    assert estimate(spec.call_budget(), 1, pricing)["planning_usd"] is None
    usage = {"total_input_tokens": 1000, "total_cached_tokens": 0, "total_output_tokens": 0, "total_thought_tokens": 0}
    assert calculate(profile.image.model, usage, pricing, "google") is not None
    assert calculate(profile.image.model, usage, pricing, "xai") is None
