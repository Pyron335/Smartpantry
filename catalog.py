"""Load the local snapshot of the Mercadona category tree."""

import json
from pathlib import Path
from typing import TypedDict


class Subcategory(TypedDict):
    id: int
    name: str


class Category(TypedDict):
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
