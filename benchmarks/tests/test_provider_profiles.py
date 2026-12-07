"""Verify profile launch, provenance checks, and provider-scoped cost planning."""

from pathlib import Path

import pytest

from Backend.ai_settings import AIProfile
from benchmarks.adapters import validate_provider_trace
from benchmarks.contracts import Architecture, Config
from benchmarks.cost import calculate, cost_breakdown, estimate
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


def test_mixed_pricing_counts_reasoning_once_and_uses_decisions_tariff():
    pricing = pricing_at(Path(__file__).resolve().parents[2] / "prices.yaml")
    usage = {"total_input_tokens": 1000, "total_cached_tokens": 100, "total_output_tokens": 300,
             "total_thought_tokens": 100, "cache_write_tokens": 0}
    model = "gpt-5.4-mini-2026-03-17"
    assert calculate(model, usage, pricing, "openai", endpoint="responses") == pytest.approx(.0020325)
    breakdown = cost_breakdown(model, usage, pricing, "openai", endpoint="responses")
    assert float(breakdown["Razonamiento"]) == pytest.approx(.00045)

    luna = usage | {"cache_write_tokens": 50}
    assert calculate("gpt-6-luna", luna, pricing, "openai", endpoint="decisions") == pytest.approx(.00009225)
    assert calculate("gpt-6-luna", luna, pricing, "openai", endpoint="responses") is None
    assert calculate("gpt-6-luna", luna | {"total_input_tokens": 272001}, pricing, "openai", endpoint="decisions") is None

    sonnet = usage | {"cache_write_tokens": 100, "cache_write_extended_tokens": 50}
    assert calculate("claude-sonnet-5-5", sonnet, pricing, "anthropic", endpoint="messages") == pytest.approx(.004935)
    sonnet.pop("cache_write_extended_tokens")
    assert calculate("claude-sonnet-5-5", sonnet, pricing, "anthropic", endpoint="messages") is None


def test_six_mixed_profiles_choose_the_classifier_strategy():
    cfg = Config.load(Path(__file__).resolve().parents[2] / "config.mixed.yaml")
    assert len(cfg.architectures) == 6
    models = [(spec.profile.image.model, spec.profile.classification.model) for spec in cfg.architectures.values()]
    assert len(set(models)) == 6
    for spec in cfg.architectures.values():
        profile = spec.profile
        assert profile.image.provider != profile.classification.provider
        expected = "split_structured" if profile.classification.provider == "anthropic" else "split_choice"
        assert profile.strategy == expected
        assert sum(spec.call_budget().values()) == 2
