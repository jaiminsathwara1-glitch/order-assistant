"""Automated unit tests for pricing, scheme, stock, credit, overdue, idempotency, and approval rules.

Run with: pytest
Does not call any LLM.
"""

from __future__ import annotations

import pytest

from db import get_connection, reset_db
from erp_engine import (
    build_order_draft,
    confirm_and_save_order,
    get_customer_account,
    get_low_stock_reorder_suggestions,
    get_tool_logs,
    list_pending_orders,
    review_order,
    search_products,
)


@pytest.fixture()
def db_path(tmp_path):
    path = tmp_path / "test_erp.db"
    reset_db(path)
    return path


def test_pricing_customer_discount_and_10_case_scheme(db_path):
    # Mehta Traders (C01): 5% discount, credit limit 1,00,000, outstanding 20,000, oldest 12d
    # 5 cases S01 (40 pcs/case @ 90) = 200 * 90 = 18,000 -> -5% = 17,100.00 (no scheme)
    # 10 cases S07 (12 pcs/case @ 140) = 120 * 140 = 16,800 -> -5% = 15,960 -> -2% = 15,640.80
    # Total = 32,740.80
    draft = build_order_draft(
        "C01",
        [
            {"sku": "S01", "quantity": 5, "unit": "cases"},
            {"sku": "S07", "quantity": 10, "unit": "cases"},
        ],
        db_path=db_path,
    )
    assert draft["ok"] is True
    assert draft["lines"][0]["scheme_discount_pct"] == 0.0
    assert draft["lines"][0]["line_total"] == 17100.00
    assert draft["lines"][1]["scheme_discount_pct"] == 2.0
    assert draft["lines"][1]["line_total"] == 15640.80
    assert draft["order_total"] == 32740.80
    assert draft["projected_status"] == "Confirmed"


def test_scheme_applies_across_split_lines_for_same_sku(db_path):
    # Two separate lines of 5 cases each for S07 = 10 cases total -> 2% scheme applies
    draft = build_order_draft(
        "C01",
        [
            {"sku": "S07", "quantity": 5, "unit": "cases"},
            {"sku": "S07", "quantity": 5, "unit": "cases"},
        ],
        db_path=db_path,
    )
    assert draft["ok"] is True
    assert len(draft["lines"]) == 1
    assert draft["lines"][0]["scheme_discount_pct"] == 2.0
    assert draft["lines"][0]["line_total"] == 15640.80


def test_stock_shortage_offers_available_quantity_and_rejects_oversell(db_path):
    # S03 has 96 pieces = 8 cases; requesting 10 cases (120 pieces) must fail and offer 8 cases
    draft = build_order_draft(
        "C01",
        [{"sku": "S03", "quantity": 10, "unit": "cases"}],
        db_path=db_path,
    )
    assert draft["ok"] is False
    assert len(draft["stock_issues"]) == 1
    issue = draft["stock_issues"][0]
    assert issue["available_pieces"] == 96
    assert issue["available_full_cases"] == 8

    # S06 has 0 stock
    draft_zero = build_order_draft(
        "C01",
        [{"sku": "S06", "quantity": 6, "unit": "cases"}],
        db_path=db_path,
    )
    assert draft_zero["ok"] is False
    assert draft_zero["stock_issues"][0]["available_pieces"] == 0


def test_credit_limit_needs_approval_and_does_not_deduct_stock(db_path):
    # Patel Kirana (C02): 0% disc, limit 50,000, outstanding 46,000, oldest 30d
    # 2 cases S08 (4 pcs/case @ 680) = 8 * 680 = 5,440 -> 46,000 + 5,440 = 51,440 > 50,000
    res = confirm_and_save_order(
        "C02",
        [{"sku": "S08", "quantity": 2, "unit": "cases"}],
        idempotency_key="patel-1",
        db_path=db_path,
    )
    assert res["ok"] is True
    assert res["order"]["status"] == "Needs approval"
    assert res["order"]["total_amount"] == 5440.00

    # Stock and outstanding must remain unchanged until approved
    with get_connection(db_path) as conn:
        stock = conn.execute("SELECT stock_pieces FROM products WHERE sku = 'S08'").fetchone()[0]
        cust = conn.execute("SELECT outstanding FROM customers WHERE id = 'C02'").fetchone()[0]
    assert stock == 40
    assert cust == 46000.00


def test_overdue_takes_priority_over_credit_limit_and_normal_orders(db_path):
    # Royal Stores (C03): 3% disc, limit 75,000, outstanding 30,000, oldest 52d (> 45)
    # Even a small order well within credit limit must become 'On hold'
    res1 = confirm_and_save_order(
        "C03",
        [{"sku": "S05", "quantity": 3, "unit": "cases"}],
        idempotency_key="royal-small",
        db_path=db_path,
    )
    assert res1["ok"] is True
    assert res1["order"]["status"] == "On hold"

    # Even if an order ALSO exceeds credit limit, 'On hold' takes priority over 'Needs approval'
    # 20 cases S01 (800 pcs @ 90) = 72,000 -> -3% = 69,840 -> -2% = 68,443.20; 30k + 68.4k > 75k
    res2 = confirm_and_save_order(
        "C03",
        [{"sku": "S01", "quantity": 20, "unit": "cases"}],
        idempotency_key="royal-big",
        db_path=db_path,
    )
    assert res2["ok"] is True
    assert res2["order"]["status"] == "On hold"


def test_confirmed_order_deducts_stock_and_updates_outstanding(db_path):
    res = confirm_and_save_order(
        "C01",
        [{"sku": "S04", "quantity": 2, "unit": "cases"}],
        idempotency_key="mehta-s04",
        db_path=db_path,
    )
    # 2 cases S04 (4 pcs/case @ 520) = 8 * 520 = 4,160 -> -5% = 3,952.00
    assert res["ok"] is True
    assert res["order"]["status"] == "Confirmed"
    assert res["order"]["total_amount"] == 3952.00

    with get_connection(db_path) as conn:
        stock = conn.execute("SELECT stock_pieces FROM products WHERE sku = 'S04'").fetchone()[0]
        outstanding = conn.execute("SELECT outstanding FROM customers WHERE id = 'C01'").fetchone()[0]
    assert stock == 52  # 60 - 8
    assert outstanding == 23952.00  # 20000 + 3952


def test_idempotency_prevents_duplicate_save_and_double_deduction(db_path):
    items = [{"sku": "S04", "quantity": 2, "unit": "cases"}]
    first = confirm_and_save_order("C01", items, idempotency_key="dup-key-1", db_path=db_path)
    second = confirm_and_save_order("C01", items, idempotency_key="dup-key-1", db_path=db_path)

    assert first["ok"] is True and first["duplicate"] is False
    assert second["ok"] is True and second["duplicate"] is True
    assert second["order"]["order_id"] == first["order"]["order_id"]

    with get_connection(db_path) as conn:
        count = conn.execute("SELECT COUNT(*) FROM orders").fetchone()[0]
        stock = conn.execute("SELECT stock_pieces FROM products WHERE sku = 'S04'").fetchone()[0]
        outstanding = conn.execute("SELECT outstanding FROM customers WHERE id = 'C01'").fetchone()[0]
    assert count == 1
    assert stock == 52
    assert outstanding == 23952.00


def test_approval_rechecks_stock_and_updates_balances(db_path):
    # Patel Kirana orders 8 cases of S03 (all 96 pieces) -> Needs approval (0% disc: 96*110 = 10,560; 46k+10.56k > 50k)
    pending = confirm_and_save_order(
        "C02",
        [{"sku": "S03", "quantity": 8, "unit": "cases"}],
        idempotency_key="patel-s03",
        db_path=db_path,
    )
    order_id = pending["order"]["order_id"]
    assert pending["order"]["status"] == "Needs approval"
    assert len(list_pending_orders(db_path=db_path)) == 1

    # Meanwhile Mehta Traders buys 2 cases (24 pieces) of S03 (Confirmed), leaving only 72 pieces
    confirm_and_save_order(
        "C01",
        [{"sku": "S03", "quantity": 2, "unit": "cases"}],
        idempotency_key="mehta-s03",
        db_path=db_path,
    )

    # Now staff tries to approve Patel's order of 96 pieces -> must fail due to stock shortage!
    failed_approval = review_order(order_id, "approve", db_path=db_path)
    assert failed_approval["ok"] is False
    assert "insufficient stock" in failed_approval["error"].lower()

    # Rejecting works cleanly and leaves stock/outstanding untouched
    rejected = review_order(order_id, "reject", staff_note="Stock ran out", db_path=db_path)
    assert rejected["ok"] is True
    assert rejected["order"]["status"] == "Rejected"

    # Now test a successful approval flow for Patel Kirana on S08 (2 cases = 8 pcs, stock = 40)
    pending2 = confirm_and_save_order(
        "C02",
        [{"sku": "S08", "quantity": 2, "unit": "cases"}],
        idempotency_key="patel-s08",
        db_path=db_path,
    )
    approved = review_order(pending2["order"]["order_id"], "approve", staff_note="OK", db_path=db_path)
    assert approved["ok"] is True
    assert approved["order"]["status"] == "Approved"

    with get_connection(db_path) as conn:
        stock_s08 = conn.execute("SELECT stock_pieces FROM products WHERE sku = 'S08'").fetchone()[0]
        patel_out = conn.execute("SELECT outstanding FROM customers WHERE id = 'C02'").fetchone()[0]
    assert stock_s08 == 32
    assert patel_out == 51440.00


def test_customer_data_isolation_and_search_aliases(db_path):
    # Cross-customer lookup must be denied
    denied = get_customer_account("C01", requested_customer_ref="Royal Stores", db_path=db_path)
    assert denied["ok"] is False
    assert "access denied" in denied["error"].lower()

    # Own account lookup succeeds
    own = get_customer_account("C01", requested_customer_ref="Mehta Traders", db_path=db_path)
    assert own["ok"] is True
    assert own["customer"]["outstanding"] == 20000.0

    # Hinglish search resolves products
    chai_matches = search_products("chai", customer_id="C01", db_path=db_path)
    assert len(chai_matches["matches"]) == 2
    tel_matches = search_products("5l tel", customer_id="C01", db_path=db_path)
    assert len(tel_matches["matches"]) == 1
    assert tel_matches["matches"][0]["sku"] == "S08"

    # Tool calls were logged
    logs = get_tool_logs(db_path=db_path)
    assert len(logs) >= 4


def test_low_stock_reorder_suggestions(db_path):
    res = get_low_stock_reorder_suggestions(threshold_cases=10, target_cases=25, db_path=db_path)
    assert res["ok"] is True
    skus = [s["sku"] for s in res["suggestions"]]
    # Seed stock: S06=0 cs (CRITICAL), S03=8 cs (MEDIUM), S08=10 cs (MEDIUM)
    assert skus == ["S06", "S03", "S08"]
    s06 = res["suggestions"][0]
    assert s06["urgency"] == "CRITICAL"
    assert s06["suggested_reorder_cases"] == 25
    assert s06["suggested_reorder_pieces"] == 600

    # After Mehta orders 5 cases of S08 (20 pcs left = 5 cs) and 6 cases of S03 -> S03 drops to 2 cs (HIGH)
    confirm_and_save_order(
        "C01",
        [{"sku": "S03", "quantity": 6, "unit": "cases"}],
        idempotency_key="s03-low",
        db_path=db_path,
    )
    res2 = get_low_stock_reorder_suggestions(threshold_cases=10, target_cases=25, db_path=db_path)
    s03 = next(s for s in res2["suggestions"] if s["sku"] == "S03")
    assert s03["urgency"] == "HIGH"
    assert s03["stock_cases"] == 2.0
    assert s03["suggested_reorder_cases"] == 23
