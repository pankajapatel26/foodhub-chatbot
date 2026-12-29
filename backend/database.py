"""Read-only access to the orders database."""
import sqlite3
from pathlib import Path
from typing import Any, Dict, List

from langchain_community.utilities.sql_database import SQLDatabase
from sqlalchemy import create_engine
from sqlalchemy.pool import NullPool

DB_PATH = Path(__file__).with_name("customer_orders.db")

OPEN_STATUSES = {"placed", "preparing food", "picked up"}   # anything else is delivered or cancelled

STATUS_LABELS = {
    "placed": "Order placed",
    "preparing food": "Being prepared",
    "picked up": "Out for delivery",
    "delivered": "Delivered",
    "canceled": "Cancelled",
}


def connect() -> sqlite3.Connection:
    """Open the database read-only, so nothing in the app can change an order."""
    return sqlite3.connect(f"{DB_PATH.resolve().as_uri()}?mode=ro", uri=True, check_same_thread=False)


def get_sql_database() -> SQLDatabase:
    """The same read-only connection, wrapped for the SQL agent."""
    return SQLDatabase(create_engine("sqlite://", creator=connect, poolclass=NullPool))


def _fetch(sql: str, params: tuple = ()) -> List[Dict[str, Any]]:
    conn = connect()
    conn.row_factory = sqlite3.Row
    try:
        return [dict(r) for r in conn.execute(sql, params).fetchall()]
    finally:
        conn.close()


def get_customer_orders(cust_id: str) -> List[Dict[str, Any]]:
    """Every order that belongs to one customer. The LLM never writes this query."""
    return _fetch("SELECT * FROM orders WHERE cust_id = ? ORDER BY order_id", (cust_id,))


def get_customer_ids() -> List[str]:
    """All customer IDs, for the demo sign-in list."""
    return [r["cust_id"] for r in _fetch("SELECT DISTINCT cust_id FROM orders ORDER BY cust_id")]


def describe_order(order: Dict[str, Any]) -> str:
    """One-line, customer-friendly description of an order."""
    status = STATUS_LABELS.get(order["order_status"], order["order_status"])
    return f"{order['order_id']} - {order['item_in_order']} ({status}, ordered at {order['order_time']})"
