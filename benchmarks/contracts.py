"""Validate configuration, versioned dataset manifests, and HTTP contracts."""

from collections import Counter
from datetime import date
from decimal import Decimal
from hashlib import sha256
import json
from pathlib import Path
from typing import Annotated, Literal

from pydantic import AliasChoices, BaseModel, ConfigDict, Field, HttpUrl, model_validator
import yaml

from Backend.ai_settings import AIProfile

Digest = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
Identifier = Annotated[str, Field(pattern=r"^[a-zA-Z0-9_-]+$")]
Nonnegative = Annotated[Decimal, Field(ge=0, allow_inf_nan=False)]


def canonical(value: object) -> str:
    """Produce stable JSON for snapshots and digest checks."""
    return json.dumps(value, sort_keys=True, ensure_ascii=False, default=str)


def digest(value: object) -> str:
    """Fingerprint a JSON-compatible value."""
    return sha256(canonical(value).encode()).hexdigest()


class Architecture(BaseModel):
    branch: str
    worktree: Path
    base_url: HttpUrl
    upload_path: str = "/api/photos"
    catalog_path: str = "/api/categories"
    metadata_path: str = "/api/benchmark/meta"
    trace_path: str = "/api/benchmark/traces/{correlation}"
    profile: AIProfile | None = None
    maximum_calls: dict[str, Annotated[int, Field(ge=0)]] = Field(default_factory=dict)

    @model_validator(mode="after")
    def check_call_budget(self):
        if (self.profile is None) != bool(self.maximum_calls):
            raise ValueError("Set a profile or the legacy maximum_calls, but not both.")
        return self

    def call_budget(self) -> dict[str, int]:
        if self.profile is None:
            return self.maximum_calls
        return dict(Counter(f"{binding.provider}/{binding.model}" for binding in self.profile.stages().values()))


class Config(BaseModel):
    model_config = ConfigDict(extra="forbid")
    architectures: dict[Identifier, Architecture]
    dataset: Path
    database: Path
    pricing: Path
    timeout_seconds: float = Field(gt=0)
    trace_timeout_seconds: float = Field(gt=0)
    retries: int = Field(ge=0)
    retry_backoff_seconds: float = Field(ge=0)
    retry_statuses: list[int] = Field(default_factory=lambda: [429, 502, 503, 504])
    concurrency_levels: list[Annotated[int, Field(ge=1)]]
    name_similarity: float = Field(ge=0, le=100)

    @classmethod
    def load(cls, path: Path) -> 'Config':
        """Load profiles and resolve local paths relative to the configuration file."""
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        architectures = data.get("architectures") if isinstance(data, dict) else None
        if isinstance(architectures, dict):
            for name, spec in architectures.items():
                reference = spec.get("profile") if isinstance(spec, dict) else None
                if isinstance(reference, str):
                    profile_path = (path.parent / reference).resolve()
                    try:
                        profile = yaml.safe_load(profile_path.read_text(encoding="utf-8"))
                        spec["profile"] = AIProfile.model_validate(profile)
                    except (OSError, ValueError, yaml.YAMLError) as error:
                        raise ValueError(f"Cannot load profile {name!r} from {profile_path}: {error}") from error
        config = cls.model_validate(data)
        for field in ("database", "dataset", "pricing"):
            setattr(config, field, (path.parent / getattr(config, field)).resolve())
        for architecture in config.architectures.values():
            architecture.worktree = (path.parent / architecture.worktree).resolve()
        return config


class Item(BaseModel):
    """Compare only expected fields while preserving raw responses separately."""

    normalized_name: str | None = Field(validation_alias=AliasChoices("normalized_name", "name"))
    quantity: Annotated[int, Field(ge=1)] | None
    weight_kg: Annotated[Decimal, Field(gt=0, allow_inf_nan=False)] | None
    line_total: Nonnegative | None
    subcategory_id: int | None
    unit_price: Nonnegative | None = None
    aliases: list[str] = Field(default_factory=list)

    @property
    def measure(self) -> str | None:
        """Return the quantity basis encoded in the API contract."""
        if self.weight_kg is not None:
            return "kg"
        return "unit" if self.quantity is not None else None


class Receipt(BaseModel):
    purchase_date: date | None
    purchase_location: str | None
    items: list[Item]


class Prediction(Item):
    """Require the HTTP contract's normalized fields and strict JSON numbers."""

    normalized_name: str | None
    quantity: Annotated[int, Field(ge=1, strict=True)] | None
    weight_kg: Annotated[float, Field(gt=0, allow_inf_nan=False, strict=True)] | None
    line_total: Annotated[float, Field(ge=0, allow_inf_nan=False, strict=True)] | None
    subcategory_id: Annotated[int, Field(strict=True)] | None


class PredictedReceipt(Receipt):
    items: list[Prediction]


class UploadResponse(BaseModel):
    media_type: Literal["image/png", "image/jpeg", "image/webp"]
    size_bytes: int = Field(gt=0)
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    extraction: PredictedReceipt | None = None
    classification_incomplete: bool = False


class DatasetEntry(BaseModel):
    id: Identifier
    group_id: Identifier
    split: Literal["development", "test"]
    variant: Literal["original", "normalized", "robustness"] = "original"
    image: Path
    ground_truth: Path | None = None
    reviewed: bool = False
    sha256: Digest
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    size_bytes: int = Field(gt=0)
    mime: Literal["image/png", "image/jpeg", "image/webp"]
    supermarket: str | None = None
    country: str | None = Field(default=None, pattern=r"^[A-Z]{2}$")
    currency: str | None = Field(default=None, pattern=r"^[A-Z]{3}$")
    product_count: int | None = Field(default=None, ge=0)
    lighting: str | None = None
    difficulty: Literal["easy", "medium", "hard"] | None = None
    source: str | None = None


class Manifest(BaseModel):
    schema_version: Literal[1] = 1
    entries: list[DatasetEntry]

    @model_validator(mode="after")
    def check_groups(self) -> 'Manifest':
        """Reject duplicate IDs and bytes and keep all variants within one split."""
        groups: dict[str, str] = {}
        ids: set[str] = set()
        images: set[str] = set()
        originals: set[str] = set()
        for entry in self.entries:
            if entry.id in ids or entry.sha256 in images:
                raise ValueError(f"Duplicate dataset ID or image bytes for {entry.id}.")
            if groups.setdefault(entry.group_id, entry.split) != entry.split:
                raise ValueError(f"Image variants for {entry.group_id} cross development/test splits.")
            if entry.reviewed and entry.ground_truth is None:
                raise ValueError(f"Reviewed entry {entry.id} requires a ground truth file.")
            if entry.variant == "original":
                if entry.group_id in originals:
                    raise ValueError(f"Group {entry.group_id} contains multiple original images.")
                originals.add(entry.group_id)
            ids.add(entry.id)
            images.add(entry.sha256)
        if groups.keys() - originals:
            raise ValueError("Every image variant must belong to a group with an original image.")
        return self


class Rate(BaseModel):
    input: Nonnegative
    cached_input: Nonnegative | None
    output: Nonnegative
    reasoning: Nonnegative
    planning_input_tokens: int = Field(ge=0)
    planning_output_and_reasoning_tokens: int = Field(ge=0)
    endpoint: str | None = None
    input_limit: int | None = Field(default=None, gt=0)
    cache_write: Nonnegative | None = None
    cache_write_extended: Nonnegative | None = None
    reasoning_in_output: bool = False
    source: HttpUrl | None = None


class Pricing(BaseModel):
    currency: Literal["USD"]
    source: HttpUrl
    rate_basis: str
    models: dict[str, Rate]


class ServiceInfo(BaseModel):
    variant: str
    models: dict[str, str]
    prompt_sha256: Digest
    catalog_sha256: Digest
    runtime_id: str
    startup_ns: int = Field(ge=0)
    pid: int | None = Field(default=None, gt=0)
    commit: str | None = None
    provider: str
    profile: AIProfile | None = None
    inference: dict


class TraceSpan(BaseModel):
    name: str
    start_ns: int = Field(ge=0)
    duration_ns: int = Field(ge=0)
    attributes: dict


class TraceRecord(BaseModel):
    model_config = ConfigDict(extra="allow")
    id: str
    runtime_id: str
    ordinal: int = Field(ge=1)
    duration_ns: int = Field(ge=0)
    spans: list[TraceSpan]
