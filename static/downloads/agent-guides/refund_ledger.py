"""Transactional local refund ledger. No external payment is performed."""
import json
from pathlib import Path
import sqlite3
import tempfile
import uuid


class RefundRejected(ValueError):
    pass


def initialize(path):
    with sqlite3.connect(path) as db:
        db.executescript("""
            CREATE TABLE IF NOT EXISTS orders (
                tenant TEXT NOT NULL, id TEXT NOT NULL,
                paid_cents INTEGER NOT NULL CHECK(paid_cents > 0),
                eligible INTEGER NOT NULL,
                PRIMARY KEY (tenant, id)
            );
            CREATE TABLE IF NOT EXISTS refunds (
                tenant TEXT NOT NULL, request_key TEXT NOT NULL,
                order_id TEXT NOT NULL, amount_cents INTEGER NOT NULL,
                refund_id TEXT NOT NULL UNIQUE,
                PRIMARY KEY (tenant, request_key),
                FOREIGN KEY (tenant, order_id) REFERENCES orders(tenant, id)
            );
        """)
        db.execute("INSERT OR IGNORE INTO orders VALUES (?, ?, ?, ?)",
                   ("shop", "A1", 4900, 1))


def refund(path, *, tenant, request_key, order_id, amount_cents):
    # tenant comes from authenticated application state, never a model's claim.
    if not all(isinstance(s, str) and s.strip()
               for s in (tenant, request_key, order_id)):
        raise RefundRejected("tenant, request_key and order_id are required")
    if type(amount_cents) is not int or amount_cents <= 0:
        raise RefundRejected("amount_cents must be a positive integer")
    db = sqlite3.connect(path, timeout=5, isolation_level=None)
    db.execute("PRAGMA foreign_keys = ON")
    try:
        # Serialize check-and-write; a separate read then write could overspend.
        db.execute("BEGIN IMMEDIATE")
        previous = db.execute(
            "SELECT order_id, amount_cents, refund_id FROM refunds "
            "WHERE tenant = ? AND request_key = ?", (tenant, request_key)
        ).fetchone()
        if previous:
            if previous[:2] != (order_id, amount_cents):
                raise RefundRejected("idempotency key reused with a different payload")
            result = {"refund_id": previous[2], "amount_cents": previous[1],
                      "replayed": True}
        else:
            order = db.execute(
                "SELECT paid_cents, eligible FROM orders WHERE tenant = ? AND id = ?",
                (tenant, order_id),
            ).fetchone()
            if not order or not order[1]:
                raise RefundRejected("order unavailable or ineligible")
            refunded = db.execute(
                "SELECT COALESCE(SUM(amount_cents), 0) FROM refunds "
                "WHERE tenant = ? AND order_id = ?", (tenant, order_id)
            ).fetchone()[0]
            if amount_cents > order[0] - refunded:
                raise RefundRejected("amount exceeds remaining refundable balance")
            refund_id = uuid.uuid4().hex
            db.execute("INSERT INTO refunds VALUES (?, ?, ?, ?, ?)",
                       (tenant, request_key, order_id, amount_cents, refund_id))
            result = {"refund_id": refund_id, "amount_cents": amount_cents,
                      "replayed": False}
        db.commit()
        return result
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()


def demo(path):
    initialize(path)
    payload = dict(tenant="shop", request_key="refund-A1-1",
                   order_id="A1", amount_cents=3000)
    first = refund(path, **payload)
    replay = refund(path, **payload)
    print("first_request:", first["amount_cents"], "cents")
    print("retry_same_receipt:", first["refund_id"] == replay["refund_id"])
    try:
        refund(path, **{**payload, "request_key": "refund-A1-2"})
    except RefundRejected as exc:
        print("second_refund:", exc)
    with sqlite3.connect(path) as db:
        total = db.execute("SELECT SUM(amount_cents) FROM refunds").fetchone()[0]
    print("total_refunded:", total, "cents")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as temp:
        demo(Path(temp) / "orders.sqlite")
