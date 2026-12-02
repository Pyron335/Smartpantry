"""Define the receipt data and extraction interface used by SmartPrint."""

from collections.abc import Sequence
from datetime import date
from decimal import Decimal, ROUND_HALF_UP
from typing import Annotated, Literal, NotRequired, Protocol, Self, TypedDict

from pydantic import (
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    PlainSerializer,
    WithJsonSchema,
    computed_field,
    field_validator,
    model_validator,
)

from catalog import SUBCATEGORY_IDS


def _decimal_from_number(value: object) -> Decimal:
    if isinstance(value, bool) or not isinstance(value, (int, float, Decimal)):
        raise ValueError("Expected a JSON number.")
    return Decimal(str(value))


ReceiptDecimal = Annotated[
    Decimal,
    Field(ge=0, max_digits=12, decimal_places=6, allow_inf_nan=False),
    BeforeValidator(_decimal_from_number),
    PlainSerializer(float, return_type=float, when_used="json"),
    WithJsonSchema({"type": "number", "minimum": 0}),
]
ReviewReason = Literal["missing_name", "missing_subcategory", "missing_line_total"]


class ExtractedProduct(BaseModel):
    """Represent a purchase line as read from the image."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    name: str | None = Field(
        min_length=1, description="Item name or description as printed on its line."
    )
    normalized_name: str | None = Field(
        min_length=1, description="Readable product name, without inventing missing details."
    )
    quantity: int | None = Field(
        ge=1,
        le=2_147_483_647,
        description="Whole number of pieces or packages for an item sold by unit, or null.",
    )
    weight_kg: ReceiptDecimal | None = Field(
        gt=0, description="Total purchased weight in kilograms for items sold by weight, or null."
    )
    line_total: ReceiptDecimal | None = Field(
        description="Printed total for this line in euros, including any discount applied to the line."
    )

    @model_validator(mode="after")
    def clear_unit_count_for_weighted_lines(self) -> Self:
        if self.weight_kg is not None:
            self.quantity = None
        return self


class ReceiptItem(ExtractedProduct):
    """Represent a purchase line with its resolved classification."""

    subcategory_id: int | None

    @field_validator("subcategory_id")
    @classmethod
    def use_known_subcategory(cls, value: int | None) -> int | None:
        return value if value in SUBCATEGORY_IDS else None

    @computed_field(
        description="Line total in euros divided by the purchased weight in kilograms or the unit count."
    )
    @property
    def unit_price(self) -> ReceiptDecimal | None:
        sold_by_weight = self.weight_kg is not None
        divisor = self.weight_kg if sold_by_weight else self.quantity
        if self.line_total is None or divisor is None:
            return None
        precision = Decimal("0.01") if sold_by_weight else Decimal("0.000001")
        return (self.line_total / divisor).quantize(precision, rounding=ROUND_HALF_UP).normalize()

    @computed_field(description="Calculated euros per kilogram rounded to two decimal places.")
    @property
    def price_per_kg(self) -> ReceiptDecimal | None:
        return self.unit_price if self.weight_kg is not None else None

    @computed_field
    @property
    def review_reasons(self) -> list[ReviewReason]:
        reasons: list[ReviewReason] = []
        if self.name is None and self.normalized_name is None:
            reasons.append("missing_name")
        if self.subcategory_id is None:
            reasons.append("missing_subcategory")
        if self.line_total is None:
            reasons.append("missing_line_total")
        return reasons

    @computed_field
    @property
    def needs_review(self) -> bool:
        return bool(self.review_reasons)


class ReceiptHeader(BaseModel):
    """Fields shared by the extracted and processed receipt."""

    model_config = ConfigDict(extra="forbid")

    purchase_date: date | None = Field(description="Printed purchase date as YYYY-MM-DD, or null.")
    purchase_location: str | None = Field(
        min_length=1,
        description="Store or seller name printed on the receipt, or null.",
    )


class ExtractedReceipt(ReceiptHeader):
    """Represent the image extraction before adding classifications."""

    items: list[ExtractedProduct] = Field(
        description="Purchased item lines in receipt order. Empty when no item lines can be identified."
    )


class Ticket(ReceiptHeader):
    """Represent a processed receipt for the API and persistence layer."""

    items: list[ReceiptItem]


class ClassificationProduct(TypedDict):
    """Minimal text sent to the classifier for a purchase line."""

    line_id: int
    normalized_name: str | None
    original_name: NotRequired[str]


class Classification(BaseModel):
    """Associate one temporary receipt line with its proposed subcategory."""

    model_config = ConfigDict(extra="forbid")

    line_id: int = Field(ge=0)
    subcategory_id: int | None


class ClassificationBatch(BaseModel):
    model_config = ConfigDict(extra="forbid")

    classifications: list[Classification]


class ReceiptExtractionError(Exception):
    """Indicate a provider failure or a response that violates its data contract."""


class ReceiptExtractor(Protocol):
    """Describe the async interface implemented by each model provider."""

    async def extract(self, image: bytes, media_type: str) -> ExtractedReceipt:
        """Extract purchased item lines from a validated image.

        Parameters
        ----------
        image : bytes
            Original image bytes held in memory.
        media_type : str
            Validated image media type, such as ``image/jpeg``.

        Returns
        -------
        ExtractedReceipt
            Receipt data validated against the SmartPrint schema.

        Raises
        ------
        ReceiptExtractionError
            If the provider fails or does not yield valid receipt data.
        TimeoutError
            If the provider request times out.
        """
        ...


class ProductClassifier(Protocol):
    """Classify a receipt's purchase lines in one text request."""

    async def classify(self, products: Sequence[ClassificationProduct]) -> list[Classification]:
        ...
