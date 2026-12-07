"""Shared configuration for receipt strategies and model providers."""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, StringConstraints, model_validator


ProviderName = Literal["google", "openai", "anthropic", "xai"]
Strategy = Literal["combined", "split_structured", "split_choice"]
Stage = Literal["combined", "extraction", "structured_classification", "choice_classification"]


class ModelBinding(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    provider: ProviderName
    model: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class AIProfile(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    strategy: Strategy
    image: ModelBinding
    classification: ModelBinding | None = None

    @model_validator(mode="after")
    def check_stages(self):
        if (self.strategy == "combined") != (self.classification is None):
            raise ValueError("Combined requires only an image model; split strategies require a classification model.")
        return self

    def stages(self) -> dict[Stage, ModelBinding]:
        if self.classification is None:
            return {"combined": self.image}
        stage: Stage = "structured_classification" if self.strategy == "split_structured" else "choice_classification"
        return {"extraction": self.image, stage: self.classification}

    def models(self) -> dict[str, str]:
        result = {"image": self.image.model}
        if self.classification is not None:
            result["classification"] = self.classification.model
        return result

    def provider(self) -> str:
        names = {binding.provider for binding in self.stages().values()}
        return names.pop() if len(names) == 1 else "mixed"
