"""Load the local snapshot of the Mercadona category tree."""

import json
from pathlib import Path
from typing import TypedDict


class Subcategory(TypedDict):
    """Describe a leaf entry that can be assigned to a purchase line."""

    id: int
    name: str


class Category(TypedDict):
    """Describe a parent category and its assignable subcategories."""

    id: int
    name: str
    subcategories: list[Subcategory]


DATA_DIR = Path(__file__).resolve().parent / "data"
CATEGORIES: list[Category] = json.loads(
    (DATA_DIR / "categories.json").read_text(encoding="utf-8")
)
SUBCATEGORY_IDS = {
    subcategory["id"]
    for category in CATEGORIES
    for subcategory in category["subcategories"]
}
