"""Verify profile launch, provenance checks, and provider-scoped cost planning."""

from pathlib import Path

import pytest

from Backend.ai_settings import AIProfile
from benchmarks.adapters import validate_provider_trace
from benchmarks.contracts import Architecture, Config
from benchmarks.cost import calculate, estimate
from benchmarks.runner import pricing_at
from benchmarks import services


def test_profile_drives_launch_validation_and_cost_budget(tmp_path):
    profile = AIProfile.model_validate({
        "strategy": "split_structured",
        "image": {"provider": "google", "model": "gemini-3.1-flash-lite"},
        "classification": {"provider": "xai", "model": "gemini-3.1-flash-lite"},
    })
    spec = Architecture(branch="integration", worktree=tmp_path, base_url="http://127.0.0.1:8000", profile=profile)
    env = services.service_environment(spec, {"SMARTPRINT_GEMINI_VARIANT": "flash-single", "SMARTPRINT_AI_PROVIDER": "gemini",
                                     "SMARTPRINT_AI_PROFILE": "old-profile", "GEMINI_API_KEY": "test-key"})
    assert AIProfile.model_validate_json(env["SMARTPRINT_AI_PROFILE"]) == profile
    assert "SMARTPRINT_AI_PROVIDER" not in env and "SMARTPRINT_GEMINI_VARIANT" not in env
    assert env["GEMINI_API_KEY"] == "test-key"
    assert services.required_api_keys(spec) == {"GEMINI_API_KEY", "XAI_API_KEY"}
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


def test_google_profiles_load_relative_to_config(tmp_path, monkeypatch):
    config_path = Path(__file__).resolve().parents[2] / "config.yaml"
    monkeypatch.chdir(tmp_path)

    config = Config.load(config_path)
    assert {name: spec.profile.strategy for name, spec in config.architectures.items()} == {
        "Llm-One-Call-google": "combined",
        "Llm-Two-Calls-google": "split_structured",
        "Llm-Decision-Call-google": "split_choice",
    }
    assert config.architectures["Llm-Two-Calls-google"].call_budget() == {"google/gemini-3.1-flash-lite": 2}
    assert config.architectures["Llm-Decision-Call-google"].profile.classification.model == "gemini-decision-1"

    copied = tmp_path / "config.yaml"
    copied.write_bytes(config_path.read_bytes())
    with pytest.raises(ValueError, match="Cannot load profile 'Llm-One-Call-google'.*llm-one-call.yaml"):
        Config.load(copied)


def test_prompt_only_requests_missing_credentials_without_persisting_them(monkeypatch):
    monkeypatch.setattr(services.sys.stdin, "isatty", lambda: True)
    source = {"OPENAI_API_KEY": "already configured"}
    prompts = []

    def hidden_input(prompt):
        prompts.append(prompt)
        return "  test-token  "

    monkeypatch.setattr(services, "getpass", hidden_input)
    assert services.prompt_for_api_keys({"OPENAI_API_KEY", "ANTHROPIC_API_KEY"}, source) == {
        "ANTHROPIC_API_KEY": "test-token"
    }
    assert prompts == ["ANTHROPIC_API_KEY (entrada oculta): "]
    assert source == {"OPENAI_API_KEY": "already configured"}


def test_prompt_requires_a_terminal_that_can_hide_input(monkeypatch):
    monkeypatch.setattr(services.sys.stdin, "isatty", lambda: False)
    with pytest.raises(ValueError, match="OPENAI_API_KEY requiere una terminal interactiva"):
        services.prompt_for_api_keys({"OPENAI_API_KEY"}, {})
