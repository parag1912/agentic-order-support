"""
SQLite access layer for the orders database.
All public functions return plain dicts (JSON-serializable).
"""

import json
import os
import sqlite3
from pathlib import Path
from typing import Optional

_DEFAULT_DB = Path(__file__).parent.parent / "data" / "orders.db"


def _db_path() -> Path:
    env = os.getenv("DB_PATH")
    return Path(env) if env else _DEFAULT_DB


def _connect() -> sqlite3.Connection:
    conn = sqlite3.connect(str(_db_path()))
    conn.row_factory = sqlite3.Row
    return conn


def _row_to_dict(row: sqlite3.Row) -> dict:
    d = dict(row)
    d["items"] = json.loads(d["items"])
    d["final_sale"] = bool(d["final_sale"])
    return d


def get_order(order_id: str) -> Optional[dict]:
    """Return the order dict for order_id, or None if not found."""
    with _connect() as conn:
        row = conn.execute(
            "SELECT * FROM orders WHERE order_id = ?", (order_id,)
        ).fetchone()
    return _row_to_dict(row) if row else None


def get_orders_by_customer(customer_id: str) -> list[dict]:
    """Return all orders for customer_id, newest first."""
    with _connect() as conn:
        rows = conn.execute(
            "SELECT * FROM orders WHERE customer_id = ? ORDER BY order_date DESC",
            (customer_id,),
        ).fetchall()
    return [_row_to_dict(r) for r in rows]


def set_order_status(order_id: str, status: str) -> bool:
    """Update order status. Returns True if a row was updated."""
    with _connect() as conn:
        cursor = conn.execute(
            "UPDATE orders SET status = ? WHERE order_id = ?",
            (status, order_id),
        )
        conn.commit()
    return cursor.rowcount > 0
