CREATE TABLE IF NOT EXISTS categories (
    id INTEGER PRIMARY KEY,
    name TEXT NOT NULL
) STRICT;

CREATE TABLE IF NOT EXISTS subcategories (
    id INTEGER PRIMARY KEY,
    category_id INTEGER NOT NULL REFERENCES categories (id),
    name TEXT NOT NULL
) STRICT;

CREATE TABLE IF NOT EXISTS receipts (
    id INTEGER PRIMARY KEY,
    purchase_date TEXT,
    purchase_location TEXT
) STRICT;

CREATE TABLE IF NOT EXISTS receipt_items (
    item_id TEXT NOT NULL,
    receipt_id INTEGER NOT NULL REFERENCES receipts (id),
    line_number INTEGER NOT NULL CHECK (line_number > 0),
    normalized_name TEXT,
    subcategory_id INTEGER REFERENCES subcategories (id),
    quantity INTEGER CHECK (quantity > 0),
    weight_kg TEXT,
    unit_price TEXT,
    line_total TEXT,
    needs_review INTEGER NOT NULL CHECK (needs_review IN (0, 1)),
    PRIMARY KEY (receipt_id, line_number)
) STRICT;
