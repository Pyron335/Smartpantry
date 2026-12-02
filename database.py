"""Read and write the relational database for extracted tickets."""

from contextlib import closing
from decimal import Decimal
from pathlib import Path
import sqlite3

from ai.contracts import Ticket
from catalog import CATEGORIES, DATA_DIR


DEFAULT_DATABASE_PATH = DATA_DIR / "smartprint.sqlite3"


def _connect(path: Path) -> sqlite3.Connection:
    connection = sqlite3.connect(path)
    connection.execute("PRAGMA foreign_keys = ON")
    return connection


def initialize_database(path: Path) -> None:
    """Create the tables and seed the catalog without removing existing data."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(_connect(path)) as connection, connection:
        connection.executescript((DATA_DIR / "schema.sql").read_text(encoding="utf-8"))
        connection.executemany(
            """INSERT INTO categories (id, name) VALUES (?, ?)
               ON CONFLICT(id) DO UPDATE SET name = excluded.name""",
            ((category["id"], category["name"]) for category in CATEGORIES),
        )
        connection.executemany(
            """INSERT INTO subcategories (id, category_id, name) VALUES (?, ?, ?)
               ON CONFLICT(id) DO UPDATE SET category_id = excluded.category_id, name = excluded.name""",
            (
                (subcategory["id"], category["id"], subcategory["name"])
                for category in CATEGORIES
                for subcategory in category["subcategories"]
            ),
        )


def save_receipt(path: Path, ticket: Ticket) -> int:
    """Save a ticket and its purchase lines in one transaction."""
    with closing(_connect(path)) as connection, connection:
        cursor = connection.execute(
            "INSERT INTO receipts (purchase_date, purchase_location) VALUES (?, ?)",
            (ticket.purchase_date.isoformat() if ticket.purchase_date else None, ticket.purchase_location),
        )
        receipt_id = cursor.lastrowid
        assert receipt_id is not None
        # Decimal values are stored as text so SQLite preserves their exact value in euros or kg.
        connection.executemany(
            """INSERT INTO receipt_items (
                   receipt_id, line_number, name, normalized_name, subcategory_id,
                   quantity, weight_kg, unit_price, line_total, needs_review
               ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                (
                    receipt_id,
                    line_number,
                    item.name,
                    item.normalized_name,
                    item.subcategory_id,
                    item.quantity,
                    format(item.weight_kg, "f") if item.weight_kg is not None else None,
                    format(item.unit_price, "f") if item.unit_price is not None else None,
                    format(item.line_total, "f") if item.line_total is not None else None,
                    item.needs_review,
                )
                for line_number, item in enumerate(ticket.items, start=1)
            ),
        )
    return receipt_id


def list_saved_products(path: Path) -> list[dict[str, object]]:
    """Return one row per saved purchase line with its catalog and receipt details."""
    with closing(_connect(path)) as connection:
        connection.row_factory = sqlite3.Row
        rows = connection.execute(
            """SELECT COALESCE(i.normalized_name, i.name) AS name,
                      i.normalized_name, i.subcategory_id,
                      c.name AS category, s.name AS subcategory,
                      r.purchase_date, r.purchase_location,
                      i.quantity, i.weight_kg, i.line_total
               FROM receipt_items AS i
               JOIN receipts AS r ON r.id = i.receipt_id
               LEFT JOIN subcategories AS s ON s.id = i.subcategory_id
               LEFT JOIN categories AS c ON c.id = s.category_id
               ORDER BY r.purchase_date DESC, r.id DESC, i.line_number"""
        ).fetchall()
    products = [dict(row) for row in rows]
    for product in products:
        for field in ("weight_kg", "line_total"):
            value = product[field]
            if value is not None:
                product[field] = Decimal(value)
    return products
