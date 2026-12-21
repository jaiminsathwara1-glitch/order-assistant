"""SQLite database schema, seed data, and reset utilities for the Distribution ERP."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Optional

DEFAULT_DB_PATH = Path(__file__).resolve().parent / "erp.db"

SEED_PRODUCTS = [
    ("S01", "Sunrise Tea 250 g", 40, 90.0, 1200),
    ("S02", "Sunrise Tea 500 g", 20, 175.0, 300),
    ("S03", "GlowWash Detergent 1 kg", 12, 110.0, 96),
    ("S04", "GlowWash Detergent 5 kg", 4, 520.0, 60),
    ("S05", "Crispo Biscuit 100 g", 60, 18.0, 3000),
    ("S06", "Crispo Biscuit 250 g", 24, 42.0, 0),
    ("S07", "PureDrop Oil 1 L", 12, 140.0, 480),
    ("S08", "PureDrop Oil 5 L", 4, 680.0, 40),
]

SEED_CUSTOMERS = [
    ("C01", "Mehta Traders", 5.0, 100000.0, 20000.0, 12),
    ("C02", "Patel Kirana", 0.0, 50000.0, 46000.0, 30),
    ("C03", "Royal Stores", 3.0, 75000.0, 30000.0, 52),
]

SCHEMA_SQL = """
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS products (
    sku TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    pieces_per_case INTEGER NOT NULL CHECK (pieces_per_case > 0),
    price_per_piece REAL NOT NULL CHECK (price_per_piece >= 0),
    stock_pieces INTEGER NOT NULL CHECK (stock_pieces >= 0)
);

CREATE TABLE IF NOT EXISTS customers (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    discount_pct REAL NOT NULL CHECK (discount_pct >= 0),
    credit_limit REAL NOT NULL CHECK (credit_limit >= 0),
    outstanding REAL NOT NULL CHECK (outstanding >= 0),
    oldest_unpaid_days INTEGER NOT NULL CHECK (oldest_unpaid_days >= 0)
);

CREATE TABLE IF NOT EXISTS orders (
    order_id INTEGER PRIMARY KEY AUTOINCREMENT,
    idempotency_key TEXT UNIQUE NOT NULL,
    customer_id TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('Confirmed', 'Needs approval', 'On hold', 'Approved', 'Rejected')),
    reason TEXT NOT NULL DEFAULT '',
    total_amount REAL NOT NULL CHECK (total_amount >= 0),
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    FOREIGN KEY (customer_id) REFERENCES customers(id)
);

CREATE TABLE IF NOT EXISTS order_items (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    order_id INTEGER NOT NULL,
    sku TEXT NOT NULL,
    product_name TEXT NOT NULL,
    pieces INTEGER NOT NULL CHECK (pieces > 0),
    cases_equivalent REAL NOT NULL CHECK (cases_equivalent > 0),
    price_per_piece REAL NOT NULL,
    customer_discount_pct REAL NOT NULL,
    scheme_discount_pct REAL NOT NULL,
    line_total REAL NOT NULL,
    FOREIGN KEY (order_id) REFERENCES orders(order_id) ON DELETE CASCADE,
    FOREIGN KEY (sku) REFERENCES products(sku)
);

CREATE TABLE IF NOT EXISTS tool_logs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp TEXT NOT NULL,
    customer_id TEXT,
    tool_name TEXT NOT NULL,
    inputs_json TEXT NOT NULL,
    result_json TEXT NOT NULL,
    success INTEGER NOT NULL CHECK (success IN (0, 1))
);
"""


def get_connection(db_path: Optional[str | Path] = None) -> sqlite3.Connection:
    """Return a SQLite connection with foreign keys and Row factory enabled."""
    path = str(db_path) if db_path is not None else str(DEFAULT_DB_PATH)
    conn = sqlite3.connect(path, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


def init_db(db_path: Optional[str | Path] = None) -> None:
    """Create tables if needed and seed initial ERP data if empty."""
    with get_connection(db_path) as conn:
        conn.executescript(SCHEMA_SQL)
        existing_products = conn.execute("SELECT COUNT(*) FROM products").fetchone()[0]
        if existing_products == 0:
            conn.executemany(
                "INSERT INTO products (sku, name, pieces_per_case, price_per_piece, stock_pieces) VALUES (?, ?, ?, ?, ?)",
                SEED_PRODUCTS,
            )
        existing_customers = conn.execute("SELECT COUNT(*) FROM customers").fetchone()[0]
        if existing_customers == 0:
            conn.executemany(
                "INSERT INTO customers (id, name, discount_pct, credit_limit, outstanding, oldest_unpaid_days) VALUES (?, ?, ?, ?, ?, ?)",
                SEED_CUSTOMERS,
            )
        conn.commit()


def reset_db(db_path: Optional[str | Path] = None) -> None:
    """Clear all orders/logs and restore products and customers to exact seed state."""
    with get_connection(db_path) as conn:
        conn.executescript(SCHEMA_SQL)
        conn.execute("DELETE FROM order_items")
        conn.execute("DELETE FROM orders")
        conn.execute("DELETE FROM tool_logs")
        try:
            conn.execute(
                "DELETE FROM sqlite_sequence WHERE name IN ('orders', 'order_items', 'tool_logs')"
            )
        except sqlite3.OperationalError:
            pass
        conn.execute("DELETE FROM products")
        conn.execute("DELETE FROM customers")
        conn.executemany(
            "INSERT INTO products (sku, name, pieces_per_case, price_per_piece, stock_pieces) VALUES (?, ?, ?, ?, ?)",
            SEED_PRODUCTS,
        )
        conn.executemany(
            "INSERT INTO customers (id, name, discount_pct, credit_limit, outstanding, oldest_unpaid_days) VALUES (?, ?, ?, ?, ?, ?)",
            SEED_CUSTOMERS,
        )
        conn.commit()


if __name__ == "__main__":
    reset_db()
    with get_connection() as conn:
        p_count = conn.execute("SELECT COUNT(*) FROM products").fetchone()[0]
        c_count = conn.execute("SELECT COUNT(*) FROM customers").fetchone()[0]
    print(f"Database initialized at {DEFAULT_DB_PATH} ({p_count} products, {c_count} customers).")
