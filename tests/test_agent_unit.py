"""Unit tests for agent tool dispatch, idempotency, and safe LLM failure handling (no live API calls)."""

from __future__ import annotations

import io
from types import SimpleNamespace

from PIL import Image

from agent import (
    ChatSession,
    TOOLS_SCHEMA,
    _execute_tool,
    _extract_quick_replies,
    extract_order_from_photo,
    run_turn,
    transcribe_voice_note,
)
from db import get_connection, reset_db
from erp_engine import get_tool_logs


def test_tools_schema_is_valid():
    names = [t["function"]["name"] for t in TOOLS_SCHEMA]
    assert names == [
        "search_products",
        "get_all_products",
        "get_customer_account",
        "update_draft_order",
        "confirm_current_draft",
    ]


def test_agent_draft_modify_and_idempotent_confirm(tmp_path):
    db_path = tmp_path / "agent_test.db"
    reset_db(db_path)
    session = ChatSession(customer_id="C01", customer_name="Mehta Traders", db_path=db_path)

    # Build initial draft
    d1 = _execute_tool(
        session,
        "update_draft_order",
        {"items": [{"sku": "S04", "quantity": 2, "unit": "cases"}]},
    )
    assert d1["ok"] is True
    assert d1["order_total"] == 3952.00

    # Modify draft before confirming
    d2 = _execute_tool(
        session,
        "update_draft_order",
        {"items": [{"sku": "S04", "quantity": 3, "unit": "cases"}]},
    )
    assert d2["ok"] is True
    assert d2["order_total"] == 5928.00

    # Confirm twice -> only 1 order saved
    c1 = _execute_tool(session, "confirm_current_draft", {})
    c2 = _execute_tool(session, "confirm_current_draft", {})
    assert c1["ok"] is True and c1["duplicate"] is False
    assert c2["ok"] is True and c2["duplicate"] is True
    assert c2["order"]["order_id"] == c1["order"]["order_id"]

    with get_connection(db_path) as conn:
        assert conn.execute("SELECT COUNT(*) FROM orders").fetchone()[0] == 1


def test_llm_missing_key_and_exception_fail_safely(tmp_path, monkeypatch):
    db_path = tmp_path / "fail_test.db"
    reset_db(db_path)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)

    session = ChatSession(customer_id="C01", customer_name="Mehta Traders", db_path=db_path)
    res = run_turn(session, "2 case GlowWash 5 kg", api_key="", model="openai/gpt-oss-120b")
    assert res["ok"] is False
    assert "GROQ_API_KEY" in res["reply"]

    # Simulate client throwing a runtime error mid-call
    class BrokenCompletions:
        def create(self, **kwargs):
            raise RuntimeError("Simulated Groq 429 rate limit")

    class BrokenClient:
        chat = SimpleNamespace(completions=BrokenCompletions())

    monkeypatch.setattr("agent._get_groq_client", lambda api_key=None: (BrokenClient(), None))
    res2 = run_turn(session, "2 case GlowWash 5 kg")
    assert res2["ok"] is False
    assert "No order was saved" in res2["reply"]
    assert len(session.messages) == 0  # Failed turn did not corrupt history

    with get_connection(db_path) as conn:
        assert conn.execute("SELECT COUNT(*) FROM orders").fetchone()[0] == 0
    logs = get_tool_logs(db_path=db_path)
    assert any(log["tool_name"] == "llm_call" and log["success"] == 0 for log in logs)


def test_extract_quick_replies_for_ambiguity_and_stock():
    tool_events = [
        {
            "tool": "search_products",
            "result": {
                "ok": True,
                "matches": [
                    {"sku": "S01", "name": "Sunrise Tea 250 g"},
                    {"sku": "S02", "name": "Sunrise Tea 500 g"},
                ],
            },
        }
    ]
    opts = _extract_quick_replies(
        tool_events,
        "Bhai, chai ke do pack size hain: 1. Sunrise Tea 250 g 2. Sunrise Tea 500 g",
    )
    assert opts == ["Sunrise Tea 250 g", "Sunrise Tea 500 g"]

    stock_events = [
        {
            "tool": "update_draft_order",
            "result": {
                "ok": False,
                "stock_issues": [
                    {
                        "product_name": "GlowWash Detergent 1 kg",
                        "available_full_cases": 8,
                        "available_remainder_pieces": 0,
                        "available_pieces": 96,
                    }
                ],
            },
        }
    ]
    assert _extract_quick_replies(stock_events, "Only 8 cases available.") == [
        "Send 8 cases of GlowWash Detergent 1 kg"
    ]


def test_voice_and_photo_extraction_and_logging(tmp_path, monkeypatch):
    db_path = tmp_path / "media_test.db"
    reset_db(db_path)

    class FakeTranscriptions:
        def create(self, **kwargs):
            assert kwargs["model"] == "whisper-large-v3-turbo"
            return SimpleNamespace(text="4 case Sunrise Tea 250 g")

    class FakeCompletions:
        def create(self, **kwargs):
            content = kwargs["messages"][0]["content"]
            assert content[1]["type"] == "image_url"
            assert content[1]["image_url"]["url"].startswith("data:image/jpeg;base64,")
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content="2 cases PureDrop Oil 5 L"))]
            )

    fake_client = SimpleNamespace(
        audio=SimpleNamespace(transcriptions=FakeTranscriptions()),
        chat=SimpleNamespace(completions=FakeCompletions()),
    )
    monkeypatch.setattr("agent._get_groq_client", lambda api_key=None: (fake_client, None))

    v_res = transcribe_voice_note(b"RIFFfakewav", filename="order.wav", customer_id="C01", db_path=db_path)
    assert v_res["ok"] is True
    assert v_res["text"] == "4 case Sunrise Tea 250 g"

    buf = io.BytesIO()
    Image.new("RGB", (100, 80), color="white").save(buf, format="PNG")
    p_res = extract_order_from_photo(buf.getvalue(), filename="note.png", customer_id="C01", db_path=db_path)
    assert p_res["ok"] is True
    assert p_res["text"] == "2 cases PureDrop Oil 5 L"

    logs = get_tool_logs(db_path=db_path)
    tool_names = {l["tool_name"] for l in logs}
    assert {"transcribe_voice_note", "extract_order_from_photo"}.issubset(tool_names)
