"""Define the receipt data and extraction interface used by SmartPrint."""

from typing import Protocol

from pydantic import BaseModel, ConfigDict, Field


class ReceiptItem(BaseModel):
    """Represent one purchased item line from the receipt."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    name: str | None = Field(
        min_length=1, description="Item name or description as printed on its line."
    )
    unit_price: float | None = Field(
        ge=0, allow_inf_nan=False, description="Unit price in major currency units, such as 14.99."
    )
    purchase_location: str | None = Field(
        min_length=1,
        description="Store or seller name printed on the receipt. Null when it cannot be identified.",
    )
    quantity: int | None = Field(
        ge=1, description="Whole number of units purchased on this item line."
    )


class TicketV3(BaseModel):
    """Represent the purchased items extracted from a receipt."""

    model_config = ConfigDict(extra="forbid")

    items: list[ReceiptItem] = Field(
        description="Purchased item lines in receipt order. Empty when no item lines can be identified."
    )


class ReceiptExtractionError(Exception):
    """Indicate a provider failure or a response that violates the ticket contract."""


class ReceiptExtractor(Protocol):
    """Describe the async interface implemented by each model provider."""

    async def extract(self, image: bytes, media_type: str) -> TicketV3:
        """Extract purchased item lines from a validated image.

        Parameters
        ----------
        image : bytes
            Original image bytes held in memory.
        media_type : str
            Validated image media type, such as ``image/jpeg``.

        Returns
        -------
        TicketV3
            Receipt data validated against the SmartPrint schema.

        Raises
        ------
        ReceiptExtractionError
            If the provider fails or does not yield valid receipt data.
        TimeoutError
            If the provider request times out.
        """
        ...
