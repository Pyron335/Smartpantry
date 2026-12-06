"""Read and write the relational database for extracted tickets."""

from contextlib import closing
from decimal import Decimal
from pathlib import Path
import sqlite3

from ai.contracts import Ticket
from catalog import CATEGORIES, DATA_DIR


DEFAULT_DATABASE_PATH = DATA_DIR / "smartprint.sqlite3"


def _connect(path: Path) -> sqlite3.Connection:
    """Open a request-scoped connection with foreign-key enforcement enabled."""
    connection = sqlite3.connect(path)
    connection.execute("PRAGMA foreign_keys = ON")
    return connection


def initialize_database(path: Path) -> None:
    """Create missing tables, backfill stable line IDs, and refresh the local catalog.

    Run the ID backfill and catalog writes under the same SQLite write transaction.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(_connect(path)) as connection, connection:
        connection.executescript((DATA_DIR / "schema.sql").read_text(encoding="utf-8"))
        connection.execute("BEGIN IMMEDIATE")
        columns = {column[1] for column in connection.execute("PRAGMA table_info(receipt_items)")}
        if "item_id" not in columns:
            connection.execute("ALTER TABLE receipt_items ADD COLUMN item_id TEXT")
        connection.execute("UPDATE receipt_items SET item_id = lower(hex(randomblob(16))) WHERE item_id IS NULL")
        connection.execute("CREATE UNIQUE INDEX IF NOT EXISTS receipt_items_item_id ON receipt_items(item_id)")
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
    """Insert a ticket and its ordered lines atomically, then return the ticket ID."""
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
                   item_id, receipt_id, line_number, normalized_name, subcategory_id,
                   quantity, weight_kg, unit_price, line_total, needs_review
               ) VALUES (lower(hex(randomblob(16))), ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                (
                    receipt_id,
                    line_number,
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


def delete_saved_receipts(path: Path) -> None:
    """Remove purchase lines before their ticket headers in a single transaction."""
    with closing(_connect(path)) as connection, connection:
        connection.execute("DELETE FROM receipt_items")
        connection.execute("DELETE FROM receipts")


def delete_saved_product(path: Path, item_id: str) -> None:
    """Remove a line by its stable public ID, plus its ticket header if it becomes empty."""
    with closing(_connect(path)) as connection, connection:
        with closing(connection.execute(
            "DELETE FROM receipt_items WHERE item_id = ? RETURNING receipt_id", (item_id,),
        )) as deleted:
            row = deleted.fetchone()
        if row is not None:
            connection.execute(
                """DELETE FROM receipts WHERE id = ?
                   AND NOT EXISTS (SELECT 1 FROM receipt_items WHERE receipt_id = receipts.id)""",
                row,
            )


def list_saved_products(path: Path) -> list[dict[str, object]]:
    """Materialize all saved lines with their catalog and receipt details.

    Prefer normalized names and fall back to the printed name in legacy databases.
    Convert stored decimal strings to Decimal before constructing response models.
    """
    with closing(_connect(path)) as connection:
        connection.row_factory = sqlite3.Row
        columns = {column["name"] for column in connection.execute("PRAGMA table_info(receipt_items)")}
        # Older tickets may only have the printed name. Use it when reading those rows.
        display_name = "COALESCE(i.normalized_name, i.name)" if "name" in columns else "i.normalized_name"
        rows = connection.execute(
            f"""SELECT i.item_id AS id, {display_name} AS normalized_name, i.subcategory_id,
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
