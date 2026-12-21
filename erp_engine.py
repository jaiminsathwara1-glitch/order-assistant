"""Deterministic ERP business rules, tool functions, and audit logging.

All pricing, discount, scheme, stock, credit, overdue, and approval logic lives
here in Python so the LLM never performs math or overrides business rules.
"""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from db import get_connection, init_db

SCHEME_MIN_CASES = 10
SCHEME_DISCOUNT_PCT = 2.0
OVERDUE_HOLD_DAYS = 45

# Bilingual (English + Hinglish) search aliases to improve deterministic lookup.
SEARCH_ALIASES = {
    "chai": "tea",
    "chay": "tea",
    "patti": "tea",
    "tel": "oil",
    "tail": "oil",
    "biscut": "biscuit",
    "biskut": "biscuit",
    "biskit": "biscuit",
    "surf": "detergent",
    "sabun": "detergent",
    "washing": "detergent",
    "powder": "detergent",
    "litre": "l",
    "liter": "l",
    "liters": "l",
    "litres": "l",
    "ltr": "l",
    "gm": "g",
    "gram": "g",
    "grams": "g",
    "kilo": "kg",
}


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def log_tool_call(
    tool_name: str,
    inputs: dict[str, Any],
    result: Any,
    customer_id: Optional[str] = None,
    success: bool = True,
    db_path: Optional[str | Path] = None,
) -> None:
    """Persist a tool invocation and its outcome in tool_logs."""
    init_db(db_path)
    with get_connection(db_path) as conn:
        conn.execute(
            """
            INSERT INTO tool_logs (timestamp, customer_id, tool_name, inputs_json, result_json, success)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                _utc_now(),
                customer_id,
                tool_name,
                json.dumps(inputs, ensure_ascii=False, default=str),
                json.dumps(result, ensure_ascii=False, default=str),
                1 if success else 0,
            ),
        )
        conn.commit()


def get_tool_logs(limit: int = 100, db_path: Optional[str | Path] = None) -> list[dict[str, Any]]:
    """Fetch recent tool logs newest-first."""
    init_db(db_path)
    with get_connection(db_path) as conn:
        rows = conn.execute(
            "SELECT * FROM tool_logs ORDER BY id DESC LIMIT ?",
            (limit,),
        ).fetchall()
        return [dict(r) for r in rows]


def _normalize_query_tokens(query: str) -> list[str]:
    """Normalize search text, split glued units (e.g. '250g' -> '250 g'), and apply aliases."""
    text = query.lower().strip()
    # Separate digits from units like 250g, 1kg, 5l
    spaced = []
    for i, ch in enumerate(text):
        if i > 0 and ch.isalpha() and text[i - 1].isdigit():
            spaced.append(" ")
        spaced.append(ch)
    cleaned = "".join(spaced)
    raw_tokens = [tok.strip(".,!?()[]{}\"'") for tok in cleaned.split()]
    tokens: list[str] = []
    for tok in raw_tokens:
        if not tok:
            continue
        tokens.append(SEARCH_ALIASES.get(tok, tok))
    return tokens


def _format_product(row: sqlite3.Row) -> dict[str, Any]:
    d = dict(row)
    ppc = d["pieces_per_case"]
    stock = d["stock_pieces"]
    d["stock_cases_full"] = stock // ppc
    d["stock_remainder_pieces"] = stock % ppc
    return d


def search_products(
    query: str,
    customer_id: Optional[str] = None,
    db_path: Optional[str | Path] = None,
) -> dict[str, Any]:
    """Find products matching a SKU or name query (supports English and Hinglish keywords)."""
    init_db(db_path)
    tokens = _normalize_query_tokens(query)
    with get_connection(db_path) as conn:
        all_rows = conn.execute("SELECT * FROM products ORDER BY sku").fetchall()

    matches: list[dict[str, Any]] = []
    if not tokens:
        matches = [_format_product(r) for r in all_rows]
    else:
        for row in all_rows:
            haystack = f"{row['sku']} {row['name']}".lower()
            haystack_tokens = set(haystack.split())
            if all((tok in haystack_tokens or tok in haystack) for tok in tokens):
                matches.append(_format_product(row))

    result = {"ok": True, "query": query, "matches": matches}
    log_tool_call(
        "search_products",
        {"query": query},
        result,
        customer_id=customer_id,
        success=True,
        db_path=db_path,
    )
    return result


def get_all_products(
    customer_id: Optional[str] = None,
    db_path: Optional[str | Path] = None,
) -> dict[str, Any]:
    """Return the full product catalog with live stock."""
    init_db(db_path)
    with get_connection(db_path) as conn:
        rows = conn.execute("SELECT * FROM products ORDER BY sku").fetchall()
    result = {"ok": True, "products": [_format_product(r) for r in rows]}
    log_tool_call(
        "get_all_products",
        {},
        result,
        customer_id=customer_id,
        success=True,
        db_path=db_path,
    )
    return result


def list_customers(db_path: Optional[str | Path] = None) -> list[dict[str, Any]]:
    """Return customer IDs and names for the UI login dropdown."""
    init_db(db_path)
    with get_connection(db_path) as conn:
        rows = conn.execute("SELECT id, name FROM customers ORDER BY id").fetchall()
    return [dict(r) for r in rows]


def get_customer_account(
    active_customer_id: str,
    requested_customer_ref: Optional[str] = None,
    db_path: Optional[str | Path] = None,
) -> dict[str, Any]:
    """Return only the active customer's account details; block cross-customer requests."""
    init_db(db_path)
    with get_connection(db_path) as conn:
        row = conn.execute(
            "SELECT * FROM customers WHERE id = ?",
            (active_customer_id,),
        ).fetchone()

    if row is None:
        res = {"ok": False, "error": f"Unknown active customer ID: {active_customer_id}"}
        log_tool_call(
            "get_customer_account",
            {"active_customer_id": active_customer_id, "requested_customer_ref": requested_customer_ref},
            res,
            customer_id=active_customer_id,
            success=False,
            db_path=db_path,
        )
        return res

    if requested_customer_ref:
        ref = requested_customer_ref.strip().lower()
        if ref and ref not in {row["id"].lower(), row["name"].lower()}:
            res = {
                "ok": False,
                "error": (
                    f"Access denied: you are signed in as {row['name']} ({row['id']}). "
                    "Account details for other customers cannot be shared."
                ),
            }
            log_tool_call(
                "get_customer_account",
                {"active_customer_id": active_customer_id, "requested_customer_ref": requested_customer_ref},
                res,
                customer_id=active_customer_id,
                success=False,
                db_path=db_path,
            )
            return res

    account = dict(row)
    account["available_credit"] = round(account["credit_limit"] - account["outstanding"], 2)
    res = {"ok": True, "customer": account}
    log_tool_call(
        "get_customer_account",
        {"active_customer_id": active_customer_id, "requested_customer_ref": requested_customer_ref},
        res,
        customer_id=active_customer_id,
        success=True,
        db_path=db_path,
    )
    return res


def _resolve_requested_pieces(item: dict[str, Any], pieces_per_case: int) -> tuple[Optional[int], Optional[str]]:
    """Convert an item request (cases or pieces) into an integer piece count."""
    if "pieces" in item and item["pieces"] is not None and "unit" not in item:
        qty = item["pieces"]
        unit = "pieces"
    else:
        qty = item.get("quantity")
        unit = str(item.get("unit", "cases")).strip().lower()

    if qty is None:
        return None, "Quantity is required."
    try:
        qty_num = float(qty)
    except (TypeError, ValueError):
        return None, f"Invalid quantity: {qty!r}"

    if qty_num <= 0:
        return None, f"Quantity must be positive, got {qty_num}."

    if unit in {"case", "cases", "peti", "petis", "box", "boxes"}:
        pieces_float = qty_num * pieces_per_case
        if abs(pieces_float - round(pieces_float)) > 1e-6:
            return None, (
                f"{qty_num} cases × {pieces_per_case} pieces/case is not a whole number of pieces."
            )
        return int(round(pieces_float)), None

    if unit in {"piece", "pieces", "pc", "pcs", "pack", "packs", "unit", "units"}:
        if abs(qty_num - round(qty_num)) > 1e-6:
            return None, f"Pieces must be a whole number, got {qty_num}."
        return int(round(qty_num)), None

    return None, f"Unsupported unit {unit!r}. Use 'cases' or 'pieces'."


def _evaluate_order_in_conn(
    conn: sqlite3.Connection,
    customer_id: str,
    items: list[dict[str, Any]],
) -> dict[str, Any]:
    """Validate items, stock, pricing, scheme, credit, and overdue rules using an open connection."""
    cust_row = conn.execute("SELECT * FROM customers WHERE id = ?", (customer_id,)).fetchone()
    if cust_row is None:
        return {"ok": False, "error": f"Customer {customer_id!r} not found."}

    if not items:
        return {"ok": False, "error": "Order has no items."}

    # Aggregate requested pieces by SKU so duplicate lines combine cleanly for stock & 10-case scheme checks.
    aggregated_pieces: dict[str, int] = {}
    product_cache: dict[str, sqlite3.Row] = {}
    validation_errors: list[str] = []

    for raw_item in items:
        sku = str(raw_item.get("sku", "")).strip().upper()
        if not sku:
            validation_errors.append("Each item must specify a valid SKU.")
            continue
        prod_row = product_cache.get(sku)
        if prod_row is None:
            prod_row = conn.execute("SELECT * FROM products WHERE sku = ?", (sku,)).fetchone()
            if prod_row is None:
                validation_errors.append(f"Unknown SKU: {sku}")
                continue
            product_cache[sku] = prod_row

        pieces, err = _resolve_requested_pieces(raw_item, prod_row["pieces_per_case"])
        if err or pieces is None:
            validation_errors.append(f"{prod_row['name']} ({sku}): {err}")
            continue
        aggregated_pieces[sku] = aggregated_pieces.get(sku, 0) + pieces

    if validation_errors:
        return {"ok": False, "error": "; ".join(validation_errors), "validation_errors": validation_errors}

    stock_issues: list[dict[str, Any]] = []
    lines: list[dict[str, Any]] = []
    customer_discount_pct = float(cust_row["discount_pct"])

    for sku, req_pieces in aggregated_pieces.items():
        prod = product_cache[sku]
        ppc = int(prod["pieces_per_case"])
        stock = int(prod["stock_pieces"])
        price_per_piece = float(prod["price_per_piece"])

        if stock <= 0:
            stock_issues.append(
                {
                    "sku": sku,
                    "product_name": prod["name"],
                    "requested_pieces": req_pieces,
                    "available_pieces": 0,
                    "available_full_cases": 0,
                    "available_remainder_pieces": 0,
                    "message": f"{prod['name']} ({sku}) is currently out of stock (0 pieces available).",
                }
            )
            continue

        if req_pieces > stock:
            avail_cases = stock // ppc
            avail_rem = stock % ppc
            avail_desc = f"{stock} pieces ({avail_cases} cases" + (
                f" + {avail_rem} pieces)" if avail_rem else ")"
            )
            stock_issues.append(
                {
                    "sku": sku,
                    "product_name": prod["name"],
                    "requested_pieces": req_pieces,
                    "available_pieces": stock,
                    "available_full_cases": avail_cases,
                    "available_remainder_pieces": avail_rem,
                    "message": (
                        f"Insufficient stock for {prod['name']} ({sku}): requested {req_pieces} pieces, "
                        f"only {avail_desc} available."
                    ),
                }
            )
            continue

        cases_equivalent = round(req_pieces / ppc, 4)
        base_amount = req_pieces * price_per_piece
        after_customer_disc = base_amount * (1.0 - customer_discount_pct / 100.0)
        scheme_discount_pct = SCHEME_DISCOUNT_PCT if cases_equivalent >= SCHEME_MIN_CASES else 0.0
        line_total = round(after_customer_disc * (1.0 - scheme_discount_pct / 100.0), 2)

        lines.append(
            {
                "sku": sku,
                "product_name": prod["name"],
                "pieces": req_pieces,
                "pieces_per_case": ppc,
                "cases_equivalent": cases_equivalent,
                "price_per_piece": price_per_piece,
                "base_amount": round(base_amount, 2),
                "customer_discount_pct": customer_discount_pct,
                "scheme_discount_pct": scheme_discount_pct,
                "line_total": line_total,
            }
        )

    if stock_issues:
        return {
            "ok": False,
            "error": "One or more items exceed available stock.",
            "stock_issues": stock_issues,
            "valid_lines": lines,
        }

    order_total = round(sum(line["line_total"] for line in lines), 2)
    outstanding = float(cust_row["outstanding"])
    credit_limit = float(cust_row["credit_limit"])
    oldest_unpaid_days = int(cust_row["oldest_unpaid_days"])
    projected_outstanding = round(outstanding + order_total, 2)

    # Priority: Overdue (> 45 days) -> On hold; else Credit exceeded -> Needs approval; else Confirmed.
    if oldest_unpaid_days > OVERDUE_HOLD_DAYS:
        status = "On hold"
        reason = (
            f"Oldest unpaid bill is {oldest_unpaid_days} days old "
            f"(exceeds {OVERDUE_HOLD_DAYS}-day limit)."
        )
    elif projected_outstanding > credit_limit:
        status = "Needs approval"
        reason = (
            f"Credit limit exceeded: outstanding ₹{outstanding:,.2f} + order ₹{order_total:,.2f} "
            f"= ₹{projected_outstanding:,.2f} > limit ₹{credit_limit:,.2f}."
        )
    else:
        status = "Confirmed"
        reason = ""

    return {
        "ok": True,
        "customer": {
            "id": cust_row["id"],
            "name": cust_row["name"],
            "discount_pct": customer_discount_pct,
            "credit_limit": credit_limit,
            "outstanding": outstanding,
            "oldest_unpaid_days": oldest_unpaid_days,
        },
        "lines": lines,
        "order_total": order_total,
        "projected_outstanding": projected_outstanding,
        "projected_status": status,
        "reason": reason,
    }


def build_order_draft(
    customer_id: str,
    items: list[dict[str, Any]],
    db_path: Optional[str | Path] = None,
) -> dict[str, Any]:
    """Calculate a complete order draft without saving it to the database."""
    init_db(db_path)
    with get_connection(db_path) as conn:
        result = _evaluate_order_in_conn(conn, customer_id, items)

    log_tool_call(
        "build_order_draft",
        {"customer_id": customer_id, "items": items},
        result,
        customer_id=customer_id,
        success=bool(result.get("ok")),
        db_path=db_path,
    )
    return result


def _fetch_order_by_id(conn: sqlite3.Connection, order_id: int) -> Optional[dict[str, Any]]:
    order_row = conn.execute(
        """
        SELECT o.*, c.name AS customer_name
        FROM orders o
        JOIN customers c ON c.id = o.customer_id
        WHERE o.order_id = ?
        """,
        (order_id,),
    ).fetchone()
    if order_row is None:
        return None
    item_rows = conn.execute(
        "SELECT * FROM order_items WHERE order_id = ? ORDER BY id",
        (order_id,),
    ).fetchall()
    order_dict = dict(order_row)
    order_dict["items"] = [dict(r) for r in item_rows]
    return order_dict


def confirm_and_save_order(
    customer_id: str,
    items: list[dict[str, Any]],
    idempotency_key: str,
    db_path: Optional[str | Path] = None,
) -> dict[str, Any]:
    """Save a confirmed order idempotently, applying stock/credit updates only if Confirmed."""
    init_db(db_path)
    key = (idempotency_key or "").strip()
    if not key:
        res = {"ok": False, "error": "idempotency_key is required to save an order."}
        log_tool_call(
            "confirm_and_save_order",
            {"customer_id": customer_id, "items": items, "idempotency_key": idempotency_key},
            res,
            customer_id=customer_id,
            success=False,
            db_path=db_path,
        )
        return res

    with get_connection(db_path) as conn:
        conn.isolation_level = None
        conn.execute("BEGIN IMMEDIATE")
        try:
            existing = conn.execute(
                "SELECT order_id, customer_id FROM orders WHERE idempotency_key = ?",
                (key,),
            ).fetchone()
            if existing is not None:
                if existing["customer_id"] != customer_id:
                    conn.execute("ROLLBACK")
                    res = {
                        "ok": False,
                        "error": "Idempotency key belongs to a different customer.",
                    }
                    log_tool_call(
                        "confirm_and_save_order",
                        {"customer_id": customer_id, "idempotency_key": key},
                        res,
                        customer_id=customer_id,
                        success=False,
                        db_path=db_path,
                    )
                    return res
                existing_order = _fetch_order_by_id(conn, existing["order_id"])
                conn.execute("COMMIT")
                res = {
                    "ok": True,
                    "duplicate": True,
                    "message": (
                        f"Order #{existing['order_id']} was already saved; duplicate confirmation ignored."
                    ),
                    "order": existing_order,
                }
                log_tool_call(
                    "confirm_and_save_order",
                    {"customer_id": customer_id, "items": items, "idempotency_key": key},
                    res,
                    customer_id=customer_id,
                    success=True,
                    db_path=db_path,
                )
                return res

            eval_res = _evaluate_order_in_conn(conn, customer_id, items)
            if not eval_res.get("ok"):
                conn.execute("ROLLBACK")
                log_tool_call(
                    "confirm_and_save_order",
                    {"customer_id": customer_id, "items": items, "idempotency_key": key},
                    eval_res,
                    customer_id=customer_id,
                    success=False,
                    db_path=db_path,
                )
                return eval_res

            now = _utc_now()
            status = eval_res["projected_status"]
            reason = eval_res["reason"]
            total_amount = eval_res["order_total"]

            cur = conn.execute(
                """
                INSERT INTO orders (idempotency_key, customer_id, status, reason, total_amount, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (key, customer_id, status, reason, total_amount, now, now),
            )
            order_id = cur.lastrowid

            for line in eval_res["lines"]:
                conn.execute(
                    """
                    INSERT INTO order_items (
                        order_id, sku, product_name, pieces, cases_equivalent,
                        price_per_piece, customer_discount_pct, scheme_discount_pct, line_total
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        order_id,
                        line["sku"],
                        line["product_name"],
                        line["pieces"],
                        line["cases_equivalent"],
                        line["price_per_piece"],
                        line["customer_discount_pct"],
                        line["scheme_discount_pct"],
                        line["line_total"],
                    ),
                )

            # Only Confirmed orders reduce stock and increase outstanding immediately.
            if status == "Confirmed":
                for line in eval_res["lines"]:
                    conn.execute(
                        "UPDATE products SET stock_pieces = stock_pieces - ? WHERE sku = ?",
                        (line["pieces"], line["sku"]),
                    )
                conn.execute(
                    "UPDATE customers SET outstanding = ROUND(outstanding + ?, 2) WHERE id = ?",
                    (total_amount, customer_id),
                )

            saved_order = _fetch_order_by_id(conn, order_id)
            conn.execute("COMMIT")
        except Exception:
            conn.execute("ROLLBACK")
            raise

    res = {
        "ok": True,
        "duplicate": False,
        "message": f"Order #{saved_order['order_id']} saved with status '{status}'.",
        "order": saved_order,
    }
    log_tool_call(
        "confirm_and_save_order",
        {"customer_id": customer_id, "items": items, "idempotency_key": key},
        res,
        customer_id=customer_id,
        success=True,
        db_path=db_path,
    )
    return res


def list_orders(
    statuses: Optional[list[str]] = None,
    db_path: Optional[str | Path] = None,
) -> list[dict[str, Any]]:
    """List orders (optionally filtered by status) along with their line items."""
    init_db(db_path)
    with get_connection(db_path) as conn:
        if statuses:
            placeholders = ",".join("?" for _ in statuses)
            rows = conn.execute(
                f"""
                SELECT o.*, c.name AS customer_name, c.credit_limit, c.outstanding, c.oldest_unpaid_days
                FROM orders o
                JOIN customers c ON c.id = o.customer_id
                WHERE o.status IN ({placeholders})
                ORDER BY o.order_id DESC
                """,
                tuple(statuses),
            ).fetchall()
        else:
            rows = conn.execute(
                """
                SELECT o.*, c.name AS customer_name, c.credit_limit, c.outstanding, c.oldest_unpaid_days
                FROM orders o
                JOIN customers c ON c.id = o.customer_id
                ORDER BY o.order_id DESC
                """
            ).fetchall()

        results: list[dict[str, Any]] = []
        for row in rows:
            d = dict(row)
            items = conn.execute(
                "SELECT * FROM order_items WHERE order_id = ? ORDER BY id",
                (d["order_id"],),
            ).fetchall()
            d["items"] = [dict(i) for i in items]
            results.append(d)
    return results


def list_pending_orders(db_path: Optional[str | Path] = None) -> list[dict[str, Any]]:
    """List orders awaiting staff decision ('Needs approval' or 'On hold')."""
    return list_orders(statuses=["Needs approval", "On hold"], db_path=db_path)


def review_order(
    order_id: int,
    action: str,
    staff_note: str = "",
    db_path: Optional[str | Path] = None,
) -> dict[str, Any]:
    """Approve or reject a waiting order; re-checks stock before approving."""
    init_db(db_path)
    act = action.strip().lower()
    if act not in {"approve", "reject"}:
        return {"ok": False, "error": f"Invalid action {action!r}. Must be 'approve' or 'reject'."}

    with get_connection(db_path) as conn:
        conn.isolation_level = None
        conn.execute("BEGIN IMMEDIATE")
        try:
            order = _fetch_order_by_id(conn, order_id)
            if order is None:
                conn.execute("ROLLBACK")
                res = {"ok": False, "error": f"Order #{order_id} not found."}
                log_tool_call(
                    "review_order",
                    {"order_id": order_id, "action": act, "staff_note": staff_note},
                    res,
                    success=False,
                    db_path=db_path,
                )
                return res

            if order["status"] not in {"Needs approval", "On hold"}:
                conn.execute("ROLLBACK")
                res = {
                    "ok": False,
                    "error": f"Order #{order_id} already has status '{order['status']}' and cannot be reviewed again.",
                }
                log_tool_call(
                    "review_order",
                    {"order_id": order_id, "action": act, "staff_note": staff_note},
                    res,
                    customer_id=order["customer_id"],
                    success=False,
                    db_path=db_path,
                )
                return res

            now = _utc_now()
            if act == "reject":
                new_reason = order["reason"]
                if staff_note.strip():
                    new_reason = f"{new_reason} | Staff note: {staff_note.strip()}".strip(" |")
                conn.execute(
                    "UPDATE orders SET status = 'Rejected', reason = ?, updated_at = ? WHERE order_id = ?",
                    (new_reason, now, order_id),
                )
                updated = _fetch_order_by_id(conn, order_id)
                conn.execute("COMMIT")
                res = {"ok": True, "message": f"Order #{order_id} rejected.", "order": updated}
                log_tool_call(
                    "review_order",
                    {"order_id": order_id, "action": act, "staff_note": staff_note},
                    res,
                    customer_id=order["customer_id"],
                    success=True,
                    db_path=db_path,
                )
                return res

            # Approve path: re-check live stock for every item first.
            shortages: list[str] = []
            for item in order["items"]:
                prod = conn.execute(
                    "SELECT stock_pieces, name FROM products WHERE sku = ?",
                    (item["sku"],),
                ).fetchone()
                if prod is None or prod["stock_pieces"] < item["pieces"]:
                    avail = 0 if prod is None else prod["stock_pieces"]
                    shortages.append(
                        f"{item['product_name']} ({item['sku']}): needs {item['pieces']} pieces, only {avail} in stock."
                    )

            if shortages:
                conn.execute("ROLLBACK")
                res = {
                    "ok": False,
                    "error": "Cannot approve order due to insufficient stock at approval time.",
                    "shortages": shortages,
                }
                log_tool_call(
                    "review_order",
                    {"order_id": order_id, "action": act, "staff_note": staff_note},
                    res,
                    customer_id=order["customer_id"],
                    success=False,
                    db_path=db_path,
                )
                return res

            for item in order["items"]:
                conn.execute(
                    "UPDATE products SET stock_pieces = stock_pieces - ? WHERE sku = ?",
                    (item["pieces"], item["sku"]),
                )
            conn.execute(
                "UPDATE customers SET outstanding = ROUND(outstanding + ?, 2) WHERE id = ?",
                (order["total_amount"], order["customer_id"]),
            )
            new_reason = order["reason"]
            if staff_note.strip():
                new_reason = f"{new_reason} | Approved note: {staff_note.strip()}".strip(" |")
            conn.execute(
                "UPDATE orders SET status = 'Approved', reason = ?, updated_at = ? WHERE order_id = ?",
                (new_reason, now, order_id),
            )
            updated = _fetch_order_by_id(conn, order_id)
            conn.execute("COMMIT")
        except Exception:
            conn.execute("ROLLBACK")
            raise

    res = {"ok": True, "message": f"Order #{order_id} approved.", "order": updated}
    log_tool_call(
        "review_order",
        {"order_id": order_id, "action": act, "staff_note": staff_note},
        res,
        customer_id=order["customer_id"],
        success=True,
        db_path=db_path,
    )
    return res


def get_low_stock_reorder_suggestions(
    threshold_cases: int = 10,
    target_cases: int = 25,
    log_call: bool = False,
    db_path: Optional[str | Path] = None,
) -> dict[str, Any]:
    """Return deterministic reorder suggestions for products at or below threshold_cases."""
    init_db(db_path)
    if threshold_cases < 0 or target_cases <= threshold_cases:
        return {
            "ok": False,
            "error": "target_cases must be greater than threshold_cases (>= 0).",
        }

    with get_connection(db_path) as conn:
        rows = conn.execute("SELECT * FROM products ORDER BY sku").fetchall()

    urgency_rank = {"CRITICAL": 0, "HIGH": 1, "MEDIUM": 2}
    suggestions: list[dict[str, Any]] = []
    for r in rows:
        ppc = int(r["pieces_per_case"])
        stock_pcs = int(r["stock_pieces"])
        stock_cases = round(stock_pcs / ppc, 2)
        if stock_cases <= threshold_cases:
            if stock_pcs == 0:
                urgency = "CRITICAL"
            elif stock_cases < 5:
                urgency = "HIGH"
            else:
                urgency = "MEDIUM"
            reorder_cases = max(1, target_cases - (stock_pcs // ppc))
            reorder_pieces = reorder_cases * ppc
            suggestions.append(
                {
                    "sku": r["sku"],
                    "product_name": r["name"],
                    "urgency": urgency,
                    "stock_pieces": stock_pcs,
                    "stock_cases": stock_cases,
                    "pieces_per_case": ppc,
                    "suggested_reorder_cases": reorder_cases,
                    "suggested_reorder_pieces": reorder_pieces,
                    "estimated_restock_value": round(reorder_pieces * float(r["price_per_piece"]), 2),
                }
            )

    suggestions.sort(key=lambda s: (urgency_rank[s["urgency"]], s["stock_cases"], s["sku"]))
    res = {
        "ok": True,
        "threshold_cases": threshold_cases,
        "target_cases": target_cases,
        "suggestions": suggestions,
    }
    if log_call:
        log_tool_call(
            "get_low_stock_reorder_suggestions",
            {"threshold_cases": threshold_cases, "target_cases": target_cases},
            res,
            success=True,
            db_path=db_path,
        )
    return res
