"""
Seed the SQLite orders database with ~40 realistic fan-gear orders.

All dates are computed relative to TODAY so return-eligibility logic
stays meaningful regardless of when you run the seed.

Run from fan-gear-agent/:
    python mcp_server/seed_data.py
    python mcp_server/seed_data.py --reset   # drops and recreates the table
"""

import argparse
import json
import os
import sqlite3
import sys
from datetime import date, timedelta
from pathlib import Path

DB_PATH = Path(os.getenv("DB_PATH", Path(__file__).parent.parent / "data" / "orders.db"))

# ---------------------------------------------------------------------------
# Schema
# ---------------------------------------------------------------------------

CREATE_TABLE = """
CREATE TABLE IF NOT EXISTS orders (
    order_id        TEXT PRIMARY KEY,
    customer_id     TEXT NOT NULL,
    customer_name   TEXT NOT NULL,
    items           TEXT NOT NULL,      -- JSON: [{name, quantity, price}]
    status          TEXT NOT NULL,      -- processing | shipped | delivered | returned
    order_date      TEXT NOT NULL,      -- YYYY-MM-DD
    tracking_number TEXT,               -- NULL for processing orders
    total           REAL NOT NULL,
    final_sale      INTEGER NOT NULL DEFAULT 0  -- 1 if any item is Final Sale
);
CREATE INDEX IF NOT EXISTS idx_customer ON orders(customer_id);
"""

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def ago(n: int) -> str:
    """ISO date string for n days before today."""
    return (date.today() - timedelta(days=n)).isoformat()


def items(*entries) -> str:
    """Serialize item list to JSON string."""
    return json.dumps(list(entries))


def item(name: str, quantity: int, price: float, final_sale: bool = False) -> dict:
    d: dict = {"name": name, "quantity": quantity, "price": price}
    if final_sale:
        d["final_sale"] = True
    return d


# ---------------------------------------------------------------------------
# Order data
#
# Return eligibility rules (all must hold):
#   status == "delivered"
#   days since order_date <= 30
#   final_sale == 0
#
# Coverage map:
#   Eligible                  : ORD-1001,02,05,08(edge),10,13,14,17,18,21,22,24,28,29,32,33,36,38
#   Not delivered (processing): ORD-1006,15,23,30,40
#   Not delivered (shipped)   : ORD-1003,11,19,27,37
#   Already returned          : ORD-1009,25,34
#   Final sale                : ORD-1004,12,20,26,35
#   Too old (>30 days)        : ORD-1007,16,31,39
# ---------------------------------------------------------------------------

def build_orders() -> list[tuple]:
    """Return list of tuples ready for executemany INSERT."""
    rows = [
        # ── CUST-001  Alice Johnson ─────────────────────────────────────────
        ("ORD-1001", "CUST-001", "Alice Johnson",
         items(item("Eagles Replica Jersey #11", 1, 89.99)),
         "delivered", ago(13), "TRK-10015821", 89.99, 0),

        ("ORD-1002", "CUST-001", "Alice Johnson",
         items(item("Chiefs Kingdom Hoodie", 1, 64.99),
               item("Lakers Logo Cap", 1, 34.99)),
         "delivered", ago(9), "TRK-10026433", 99.98, 0),

        ("ORD-1003", "CUST-001", "Alice Johnson",
         items(item("Cowboys Star Snapback", 1, 29.99)),
         "shipped", ago(4), "TRK-10037295", 29.99, 0),

        ("ORD-1004", "CUST-001", "Alice Johnson",
         items(item("Bulls #23 Throwback Jersey", 1, 94.99, final_sale=True)),
         "delivered", ago(43), "TRK-10048647", 94.99, 1),

        # ── CUST-002  Bob Smith ──────────────────────────────────────────────
        ("ORD-1005", "CUST-002", "Bob Smith",
         items(item("Yankees Pinstripe Jersey", 1, 79.99)),
         "delivered", ago(6), "TRK-10059382", 79.99, 0),

        ("ORD-1006", "CUST-002", "Bob Smith",
         items(item("Bears Retro Zip-Up Jacket", 1, 129.99)),
         "processing", ago(2), None, 129.99, 0),

        ("ORD-1007", "CUST-002", "Bob Smith",
         items(item("Packers Lambeau Scarf", 1, 19.99),
               item("Steelers Terrible Towel 3-Pack", 1, 29.99)),
         "delivered", ago(55), "TRK-10075931", 49.98, 0),

        ("ORD-1008", "CUST-002", "Bob Smith",
         items(item("Dodgers World Series Cap", 1, 39.99)),
         "delivered", ago(30), "TRK-10082847", 39.99, 0),  # edge: exactly 30 days

        # ── CUST-003  Carol Davis ────────────────────────────────────────────
        ("ORD-1009", "CUST-003", "Carol Davis",
         items(item("Heat Vice City Jersey", 1, 89.99)),
         "returned", ago(19), "TRK-10093764", 89.99, 0),

        ("ORD-1010", "CUST-003", "Carol Davis",
         items(item("Bruins Winter Classic Hoodie", 1, 69.99)),
         "delivered", ago(11), "TRK-10106382", 69.99, 0),

        ("ORD-1011", "CUST-003", "Carol Davis",
         items(item("Warriors Splash Bros Tee", 1, 29.99)),
         "shipped", ago(3), "TRK-10118495", 29.99, 0),

        ("ORD-1012", "CUST-003", "Carol Davis",
         items(item("Patriots Legacy Collector Tee", 1, 44.99, final_sale=True)),
         "delivered", ago(14), "TRK-10125631", 44.99, 1),

        # ── CUST-004  David Wilson ───────────────────────────────────────────
        ("ORD-1013", "CUST-004", "David Wilson",
         items(item("Knicks City Edition Jersey", 1, 84.99)),
         "delivered", ago(8), "TRK-10136842", 84.99, 0),

        ("ORD-1014", "CUST-004", "David Wilson",
         items(item("Broncos Orange Crush Hat", 1, 27.99),
               item("Seahawks 12th Man Flag", 1, 22.99)),
         "delivered", ago(5), "TRK-10147293", 50.98, 0),

        ("ORD-1015", "CUST-004", "David Wilson",
         items(item("Red Sox Nation Zip-Up", 1, 59.99)),
         "processing", ago(1), None, 59.99, 0),

        ("ORD-1016", "CUST-004", "David Wilson",
         items(item("Celtics Championship Tee", 1, 24.99)),
         "delivered", ago(90), "TRK-10165182", 24.99, 0),

        # ── CUST-005  Eva Martinez ───────────────────────────────────────────
        ("ORD-1017", "CUST-005", "Eva Martinez",
         items(item("Lakers Logo Cap", 1, 34.99),
               item("Warriors Splash Bros Tee", 1, 29.99)),
         "delivered", ago(12), "TRK-10175937", 64.98, 0),

        ("ORD-1018", "CUST-005", "Eva Martinez",
         items(item("Golden State Warriors Pint Glass Set", 2, 14.99)),
         "delivered", ago(7), "TRK-10186284", 29.98, 0),

        ("ORD-1019", "CUST-005", "Eva Martinez",
         items(item("Eagles Replica Jersey #11", 1, 89.99),
               item("Chiefs Kingdom Hoodie", 1, 64.99)),
         "shipped", ago(3), "TRK-10197463", 154.98, 0),

        ("ORD-1020", "CUST-005", "Eva Martinez",
         items(item("Bulls #23 Throwback Jersey", 1, 94.99, final_sale=True)),
         "delivered", ago(126), "TRK-10208374", 94.99, 1),

        # ── CUST-006  Frank Brown ────────────────────────────────────────────
        ("ORD-1021", "CUST-006", "Frank Brown",
         items(item("Yankees Pinstripe Jersey", 1, 79.99)),
         "delivered", ago(10), "TRK-10215639", 79.99, 0),

        ("ORD-1022", "CUST-006", "Frank Brown",
         items(item("Bears Retro Zip-Up Jacket", 1, 129.99)),
         "delivered", ago(24), "TRK-10226481", 129.99, 0),

        ("ORD-1023", "CUST-006", "Frank Brown",
         items(item("Celtics Championship Tee", 1, 24.99),
               item("Warriors Splash Bros Tee", 1, 29.99)),
         "processing", ago(1), None, 54.98, 0),

        # ── CUST-007  Grace Lee ──────────────────────────────────────────────
        ("ORD-1024", "CUST-007", "Grace Lee",
         items(item("Knicks City Edition Jersey", 1, 84.99)),
         "delivered", ago(16), "TRK-10246382", 84.99, 0),

        ("ORD-1025", "CUST-007", "Grace Lee",
         items(item("Dodgers World Series Cap", 1, 39.99)),
         "returned", ago(34), "TRK-10256841", 39.99, 0),

        ("ORD-1026", "CUST-007", "Grace Lee",
         items(item("Patriots Legacy Collector Tee", 1, 44.99, final_sale=True)),
         "delivered", ago(70), "TRK-10267293", 44.99, 1),

        ("ORD-1027", "CUST-007", "Grace Lee",
         items(item("Heat Vice City Jersey", 1, 89.99)),
         "shipped", ago(2), "TRK-10278364", 89.99, 0),

        # ── CUST-008  Henry Taylor ───────────────────────────────────────────
        ("ORD-1028", "CUST-008", "Henry Taylor",
         items(item("Steelers Terrible Towel 3-Pack", 1, 29.99)),
         "delivered", ago(13), "TRK-10285927", 29.99, 0),

        ("ORD-1029", "CUST-008", "Henry Taylor",
         items(item("Seahawks 12th Man Flag", 1, 22.99),
               item("Broncos Orange Crush Hat", 1, 27.99)),
         "delivered", ago(26), "TRK-10296481", 50.98, 0),

        ("ORD-1030", "CUST-008", "Henry Taylor",
         items(item("Red Sox Nation Zip-Up", 1, 59.99)),
         "processing", ago(0), None, 59.99, 0),

        ("ORD-1031", "CUST-008", "Henry Taylor",
         items(item("Packers Lambeau Scarf", 2, 19.99)),
         "delivered", ago(53), "TRK-10316284", 39.98, 0),

        # ── CUST-009  Isabella Anderson ──────────────────────────────────────
        ("ORD-1032", "CUST-009", "Isabella Anderson",
         items(item("Lakers Logo Cap", 1, 34.99)),
         "delivered", ago(6), "TRK-10325937", 34.99, 0),

        ("ORD-1033", "CUST-009", "Isabella Anderson",
         items(item("Eagles Replica Jersey #11", 1, 89.99)),
         "delivered", ago(28), "TRK-10336482", 89.99, 0),

        ("ORD-1034", "CUST-009", "Isabella Anderson",
         items(item("Cowboys Star Snapback", 1, 29.99)),
         "returned", ago(13), "TRK-10347293", 29.99, 0),

        ("ORD-1035", "CUST-009", "Isabella Anderson",
         items(item("Bulls #23 Throwback Jersey", 1, 94.99, final_sale=True)),
         "delivered", ago(144), "TRK-10358641", 94.99, 1),

        # ── CUST-010  James Thompson ─────────────────────────────────────────
        ("ORD-1036", "CUST-010", "James Thompson",
         items(item("Chiefs Kingdom Hoodie", 1, 64.99)),
         "delivered", ago(9), "TRK-10365927", 64.99, 0),

        ("ORD-1037", "CUST-010", "James Thompson",
         items(item("Bears Retro Zip-Up Jacket", 1, 129.99)),
         "shipped", ago(4), "TRK-10377483", 129.99, 0),

        ("ORD-1038", "CUST-010", "James Thompson",
         items(item("Dodgers World Series Cap", 1, 39.99),
               item("Yankees Pinstripe Jersey", 1, 79.99)),
         "delivered", ago(22), "TRK-10386294", 119.98, 0),

        ("ORD-1039", "CUST-010", "James Thompson",
         items(item("Golden State Warriors Pint Glass Set", 1, 14.99)),
         "delivered", ago(65), "TRK-10396847", 14.99, 0),

        ("ORD-1040", "CUST-010", "James Thompson",
         items(item("Celtics Championship Tee", 1, 24.99)),
         "processing", ago(0), None, 24.99, 0),
    ]
    return rows


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def seed(reset: bool = False) -> None:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(DB_PATH))
    try:
        if reset:
            conn.execute("DROP TABLE IF EXISTS orders")
            print("Dropped existing orders table.")
        for statement in CREATE_TABLE.strip().split(";"):
            s = statement.strip()
            if s:
                conn.execute(s)
        orders = build_orders()
        conn.executemany(
            """INSERT OR REPLACE INTO orders
               (order_id, customer_id, customer_name, items, status,
                order_date, tracking_number, total, final_sale)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            orders,
        )
        conn.commit()
        print(f"Seeded {len(orders)} orders into {DB_PATH}")
        print(f"Reference date: {date.today().isoformat()} (return eligibility computed from this)")
    finally:
        conn.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Seed the fan-gear orders database.")
    parser.add_argument("--reset", action="store_true", help="Drop and recreate the table before seeding.")
    args = parser.parse_args()
    seed(reset=args.reset)
