"""Streamlit UI for the Distribution ERP Order Desk Assistant & Staff Approval Screen."""

from __future__ import annotations

import os
from typing import Any, Optional

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

from agent import (
    ChatSession,
    DEFAULT_GROQ_MODEL,
    _execute_tool,
    extract_order_from_photo,
    run_turn,
    transcribe_voice_note,
)
from db import get_connection, init_db, reset_db
from erp_engine import (
    get_low_stock_reorder_suggestions,
    get_tool_logs,
    list_customers,
    list_orders,
    list_pending_orders,
    review_order,
)

load_dotenv()
init_db()

st.set_page_config(
    page_title="Distribution ERP Order Desk Assistant",
    page_icon="📦",
    layout="wide",
)

CUSTOM_CSS = """
<style>
.block-container {
    padding-top: 1.5rem;
    padding-bottom: 2rem;
}
.status-pill {
    display: inline-block;
    padding: 0.2rem 0.6rem;
    border-radius: 999px;
    font-size: 0.8rem;
    font-weight: 600;
}
.pill-confirmed { background-color: #dcfce7; color: #166534; }
.pill-ready     { background-color: #dbeafe; color: #1e40af; }
.pill-approval  { background-color: #fef3c7; color: #92400e; }
.pill-hold      { background-color: #fee2e2; color: #991b1b; }
.pill-rejected  { background-color: #f3f4f6; color: #374151; }
</style>
"""


def _status_pill(status: str) -> str:
    cls = {
        "Confirmed": "pill-confirmed",
        "Approved": "pill-confirmed",
        "Draft — Ready to Confirm": "pill-ready",
        "Needs approval": "pill-approval",
        "On hold": "pill-hold",
        "Rejected": "pill-rejected",
    }.get(status, "pill-rejected")
    return f'<span class="status-pill {cls}">{status}</span>'


def _get_or_create_session(customer_id: str, customer_name: str) -> ChatSession:
    if "chat_sessions" not in st.session_state:
        st.session_state.chat_sessions = {}
    if customer_id not in st.session_state.chat_sessions:
        st.session_state.chat_sessions[customer_id] = ChatSession(
            customer_id=customer_id,
            customer_name=customer_name,
        )
    return st.session_state.chat_sessions[customer_id]


def _read_customer_snapshot(customer_id: str) -> Optional[dict]:
    """Read active customer account directly for UI display without adding tool_logs noise."""
    with get_connection() as conn:
        row = conn.execute("SELECT * FROM customers WHERE id = ?", (customer_id,)).fetchone()
    if row is None:
        return None
    d = dict(row)
    d["available_credit"] = round(d["credit_limit"] - d["outstanding"], 2)
    return d


def _render_sidebar() -> tuple[str, str, str, str]:
    st.sidebar.title("⚙️ Order Desk Controls")

    customers = list_customers()
    customer_map = {f"{c['name']} ({c['id']})": c for c in customers}
    labels = list(customer_map.keys())

    selected_label = st.sidebar.selectbox(
        "Select Customer Account",
        options=labels,
        index=0,
        help="The assistant only shares account details for the selected customer.",
    )
    selected = customer_map[selected_label]
    cust_id = selected["id"]
    cust_name = selected["name"]

    acct = _read_customer_snapshot(cust_id)
    if acct:
        st.sidebar.markdown("### Account Summary")
        st.sidebar.markdown(
            f"- **Customer:** {acct['name']} (`{acct['id']}`)\n"
            f"- **Standard Discount:** {acct['discount_pct']:.0f}%\n"
            f"- **Credit Limit:** ₹{acct['credit_limit']:,.2f}\n"
            f"- **Outstanding:** ₹{acct['outstanding']:,.2f}\n"
            f"- **Available Credit:** ₹{acct['available_credit']:,.2f}\n"
            f"- **Oldest Unpaid Bill:** {acct['oldest_unpaid_days']} days"
        )
        if acct["oldest_unpaid_days"] > 45:
            st.sidebar.warning("Account overdue (> 45 days): new orders will be placed On hold.")

    st.sidebar.divider()
    env_key = (os.getenv("GROQ_API_KEY") or "").strip()
    if env_key and env_key != "your_groq_api_key_here":
        st.sidebar.success("Groq API key loaded from `.env`")
        api_key = env_key
    else:
        api_key = st.sidebar.text_input(
            "Groq API Key",
            type="password",
            placeholder="gsk_...",
            help="Or set GROQ_API_KEY in a local .env file.",
        )

    model_options = ["qwen/qwen3.8-27b", "openai/gpt-oss-120b", "openai/gpt-oss-20b"]
    env_model = (os.getenv("GROQ_MODEL") or DEFAULT_GROQ_MODEL).strip()
    if env_model and env_model not in model_options:
        model_options.insert(0, env_model)
    default_idx = model_options.index(env_model) if env_model in model_options else 0

    model_name = st.sidebar.selectbox(
        "Groq Model",
        options=model_options,
        index=default_idx,
        help="Switch models anytime if one hits Groq's free-tier rate limit.",
    )

    col1, col2 = st.sidebar.columns(2)
    with col1:
        if st.button("New Chat", width="stretch"):
            st.session_state.setdefault("chat_sessions", {})[cust_id] = ChatSession(
                customer_id=cust_id,
                customer_name=cust_name,
            )
            st.rerun()
    with col2:
        if st.button("Reset DB", type="secondary", width="stretch"):
            reset_db()
            st.session_state.chat_sessions = {}
            st.sidebar.success("Database reset to seed data.")
            st.rerun()

    return cust_id, cust_name, api_key, model_name


def _render_kpi_strip(cust_id: str, session: ChatSession, pending_count: int) -> None:
    acct = _read_customer_snapshot(cust_id)
    avail = acct["available_credit"] if acct else 0.0
    disc = acct["discount_pct"] if acct else 0.0
    draft_total = session.current_draft["order_total"] if session.current_draft else 0.0
    draft_state = (
        f"Order #{session.last_saved_order['order_id']} ({session.last_saved_order['status']})"
        if session.draft_confirmed and session.last_saved_order
        else ("Active Draft" if session.current_draft else "No Draft")
    )

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Active Customer", session.customer_name, f"{disc:.0f}% standard discount")
    k2.metric("Available Credit", f"₹{avail:,.2f}", f"Oldest bill: {acct['oldest_unpaid_days']}d" if acct else None)
    k3.metric("Current Draft Total", f"₹{draft_total:,.2f}", draft_state)
    k4.metric("Pending Staff Approvals", str(pending_count), "Waiting review" if pending_count else "All clear")


def _render_draft_panel(session: ChatSession) -> None:
    st.subheader("🧾 Current Order Draft")
    if not session.current_draft:
        st.info("No active draft yet. Send an order message in the chat to build a draft.")
        return

    draft = session.current_draft
    if session.last_saved_order and session.draft_confirmed:
        st.success(
            f"Saved as **Order #{session.last_saved_order['order_id']}** "
            f"(Status: **{session.last_saved_order['status']}**)"
        )
    else:
        st.caption("State: **Draft — awaiting your confirmation**")

    lines_df = pd.DataFrame(
        [
            {
                "SKU": l["sku"],
                "Product": l["product_name"],
                "Qty": f"{l['cases_equivalent']:g} cs ({l['pieces']} pcs)",
                "Rate/Pc": f"₹{l['price_per_piece']:,.2f}",
                "Cust %": f"{l['customer_discount_pct']:g}%",
                "Scheme %": f"{l['scheme_discount_pct']:g}%",
                "Line Total": f"₹{l['line_total']:,.2f}",
            }
            for l in draft["lines"]
        ]
    )
    st.dataframe(lines_df, width="stretch", hide_index=True)

    c_tot, c_stat = st.columns(2)
    with c_tot:
        st.metric("Order Total", f"₹{draft['order_total']:,.2f}")
    with c_stat:
        if session.draft_confirmed and session.last_saved_order:
            st.markdown("**Order Status**")
            st.markdown(_status_pill(session.last_saved_order["status"]), unsafe_allow_html=True)
        else:
            proj = draft["projected_status"]
            label = "Draft — Ready to Confirm" if proj == "Confirmed" else proj
            st.markdown("**On Confirmation**")
            st.markdown(_status_pill(label), unsafe_allow_html=True)

    if draft["reason"]:
        if draft["projected_status"] == "On hold":
            st.error(draft["reason"])
        else:
            st.warning(draft["reason"])

    scheme_applied = any(l["scheme_discount_pct"] > 0 for l in draft["lines"])
    if scheme_applied:
        st.caption("Includes extra 2% bulk scheme on lines with 10+ cases (applied after customer discount).")

    if not session.draft_confirmed:
        btn_confirm, btn_cancel = st.columns(2)
        with btn_confirm:
            if st.button(
                "✅ Confirm Order",
                key=f"confirm_btn_{session.customer_id}",
                type="primary",
                width="stretch",
            ):
                res = _execute_tool(session, "confirm_current_draft", {})
                session.quick_replies = []
                if res.get("ok"):
                    order = res["order"]
                    session.messages = list(session.messages) + [
                        {
                            "role": "assistant",
                            "content": (
                                f"✅ Order #{order['order_id']} saved with status "
                                f"**{order['status']}** (Total: ₹{order['total_amount']:,.2f})."
                            ),
                        }
                    ]
                else:
                    session.messages = list(session.messages) + [
                        {
                            "role": "assistant",
                            "content": f"⚠️ Could not save order: {res.get('error', 'Unknown error')}",
                        }
                    ]
                st.rerun()
        with btn_cancel:
            if st.button(
                "❌ Cancel Draft",
                key=f"cancel_btn_{session.customer_id}",
                type="secondary",
                width="stretch",
            ):
                _execute_tool(session, "update_draft_order", {"items": []})
                session.messages = list(session.messages) + [
                    {
                        "role": "assistant",
                        "content": "❌ Draft cancelled. Let me know what you'd like to order next.",
                    }
                ]
                st.rerun()


def _render_quick_catalog_expander() -> None:
    with st.expander("📋 Quick Catalog & Live Stock", expanded=False):
        with get_connection() as conn:
            rows = [dict(r) for r in conn.execute("SELECT * FROM products ORDER BY sku").fetchall()]
        df = pd.DataFrame(
            [
                {
                    "SKU": r["sku"],
                    "Product": r["name"],
                    "Pcs/Case": r["pieces_per_case"],
                    "Price/Pc": f"₹{r['price_per_piece']:,.0f}",
                    "Stock": f"{r['stock_pieces']} pcs ({r['stock_pieces'] // r['pieces_per_case']} cs)",
                }
                for r in rows
            ]
        )
        st.dataframe(df, width="stretch", hide_index=True)


def _submit_chat_prompt(session: ChatSession, prompt: str, api_key: str, model_name: str) -> None:
    with st.chat_message("user"):
        st.markdown(prompt)
    with st.chat_message("assistant"):
        with st.spinner("Checking catalog, stock & credit rules..."):
            result = run_turn(
                session=session,
                user_message=prompt,
                api_key=api_key,
                model=model_name,
            )
        st.markdown(result["reply"])
        if result.get("tool_events"):
            with st.expander("Tools used in this turn", expanded=False):
                for ev in result["tool_events"]:
                    st.json(ev)


def _render_voice_and_photo_input(cust_id: str, api_key: str) -> Optional[str]:
    """Optional v2 inputs: voice-note transcription and handwritten order photo reader."""
    submitted_text: Optional[str] = None
    nonce_key = f"media_nonce_{cust_id}"
    nonce = st.session_state.setdefault(nonce_key, 0)

    with st.expander("🎙️ Voice Note or 📷 Photo Order (v2)", expanded=False):
        v_col, p_col = st.columns(2)
        with v_col:
            st.markdown("**🎙️ Voice Note Order**")
            recorded = st.audio_input("Record voice note", key=f"mic_{cust_id}_{nonce}")
            uploaded_audio = st.file_uploader(
                "Or upload audio",
                type=["wav", "mp3", "m4a", "ogg", "webm"],
                key=f"aud_{cust_id}_{nonce}",
            )
            audio_src = recorded or uploaded_audio
            if st.button(
                "🎙️ Transcribe & Send",
                key=f"send_voice_{cust_id}",
                disabled=audio_src is None,
                width="stretch",
            ):
                if audio_src is not None:
                    with st.spinner("Transcribing voice note with Groq Whisper..."):
                        res = transcribe_voice_note(
                            audio_bytes=audio_src.getvalue(),
                            filename=getattr(audio_src, "name", "voice.wav"),
                            customer_id=cust_id,
                            api_key=api_key,
                        )
                    if res.get("ok"):
                        st.info(f"Heard: *{res['text']}*")
                        submitted_text = res["text"]
                        st.session_state[nonce_key] = nonce + 1
                    else:
                        st.error(res.get("error", "Could not transcribe voice note."))

        with p_col:
            st.markdown("**📷 Handwritten Order Photo**")
            photo = st.file_uploader(
                "Upload order photo",
                type=["png", "jpg", "jpeg", "webp"],
                key=f"img_{cust_id}_{nonce}",
            )
            if photo is not None:
                st.image(photo, width=200)
            if st.button(
                "📷 Read Photo & Send",
                key=f"send_photo_{cust_id}",
                disabled=photo is None,
                width="stretch",
            ):
                if photo is not None:
                    with st.spinner("Reading handwritten order with Groq Vision..."):
                        res = extract_order_from_photo(
                            image_bytes=photo.getvalue(),
                            filename=getattr(photo, "name", "order_photo.jpg"),
                            customer_id=cust_id,
                            api_key=api_key,
                        )
                    if res.get("ok"):
                        st.info(f"Extracted:\n{res['text']}")
                        submitted_text = f"Order from handwritten photo:\n{res['text']}"
                        st.session_state[nonce_key] = nonce + 1
                    else:
                        st.error(res.get("error", "Could not read photo."))

        has_media = audio_src is not None or photo is not None
        if st.button(
            "🗑️ Clear Voice & Photo",
            key=f"clear_media_{cust_id}",
            disabled=not has_media,
            width="stretch",
        ):
            st.session_state[nonce_key] = nonce + 1
            st.rerun()
    return submitted_text


def _render_chat_tab(
    cust_id: str,
    cust_name: str,
    api_key: str,
) -> tuple[ChatSession, Optional[str], Any]:
    session = _get_or_create_session(cust_id, cust_name)

    chat_col, draft_col = st.columns([3, 2], gap="large")

    with chat_col:
        st.subheader(f"💬 Order Chat — {cust_name}")

        # 1-click sample prompts for fast testing / demo
        sample_prompts = [
            ("Sample 1: Tea + Oil", "5 case Sunrise Tea 250 g and 10 case PureDrop 1 L."),
            ("Sample 2: Hinglish", "Bhai 4 peti chai bhej do."),
            ("Sample 3: Confirm", "Confirm"),
        ]
        s_cols = st.columns(len(sample_prompts))
        clicked_sample: Optional[str] = None
        for idx, (label, text) in enumerate(sample_prompts):
            if s_cols[idx].button(label, key=f"sample_{cust_id}_{idx}", width="stretch"):
                clicked_sample = text

        media_prompt = _render_voice_and_photo_input(cust_id, api_key)
        if media_prompt:
            clicked_sample = media_prompt

        visible_msgs = [
            m for m in session.messages if m["role"] in ("user", "assistant") and m.get("content")
        ]
        if not visible_msgs:
            st.caption(
                "Type an English or Hinglish order below, or click a sample prompt above to test."
            )

        for msg in visible_msgs:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])

        if session.quick_replies:
            st.caption("Quick options — click to select:")
            q_cols = st.columns(len(session.quick_replies))
            for idx, opt in enumerate(session.quick_replies):
                if q_cols[idx].button(opt, key=f"qr_{cust_id}_{len(visible_msgs)}_{idx}", width="stretch"):
                    clicked_sample = opt

    with draft_col:
        _render_draft_panel(session)
        _render_quick_catalog_expander()

    return session, clicked_sample, chat_col


def _render_approval_tab() -> None:
    st.subheader("🛡️ Staff Approval Queue")
    pending = list_pending_orders()

    if not pending:
        st.success("No orders currently waiting for approval or on hold.")
    else:
        for order in pending:
            with st.container(border=True):
                top_l, top_r = st.columns([3, 1])
                with top_l:
                    st.markdown(
                        f"### Order #{order['order_id']} — {order['customer_name']} (`{order['customer_id']}`)"
                    )
                    st.markdown(
                        f"{_status_pill(order['status'])} &nbsp;&nbsp; **Total:** ₹{order['total_amount']:,.2f}",
                        unsafe_allow_html=True,
                    )
                    st.markdown(f"**Reason:** {order['reason']}")
                    st.caption(
                        f"Customer Snapshot → Credit Limit: ₹{order['credit_limit']:,.2f} | "
                        f"Outstanding: ₹{order['outstanding']:,.2f} | "
                        f"Oldest Unpaid: {order['oldest_unpaid_days']} days"
                    )
                with top_r:
                    st.caption(f"Created:\n{order['created_at']}")

                items_df = pd.DataFrame(
                    [
                        {
                            "SKU": it["sku"],
                            "Product": it["product_name"],
                            "Qty": f"{it['cases_equivalent']:g} cs ({it['pieces']} pcs)",
                            "Rate/Pc": f"₹{it['price_per_piece']:,.2f}",
                            "Cust %": f"{it['customer_discount_pct']:g}%",
                            "Scheme %": f"{it['scheme_discount_pct']:g}%",
                            "Line Total": f"₹{it['line_total']:,.2f}",
                        }
                        for it in order["items"]
                    ]
                )
                st.dataframe(items_df, width="stretch", hide_index=True)

                note = st.text_input(
                    "Staff note (optional)",
                    key=f"note_{order['order_id']}",
                    placeholder="e.g. Payment promised by Friday",
                )
                btn_approve, btn_reject, _ = st.columns([1, 1, 4])
                with btn_approve:
                    if st.button("✅ Approve", key=f"approve_{order['order_id']}", type="primary"):
                        res = review_order(order["order_id"], "approve", staff_note=note)
                        if res.get("ok"):
                            st.success(res["message"])
                            st.rerun()
                        else:
                            st.error(res.get("error", "Approval failed."))
                            for s in res.get("shortages", []):
                                st.warning(s)
                with btn_reject:
                    if st.button("❌ Reject", key=f"reject_{order['order_id']}"):
                        res = review_order(order["order_id"], "reject", staff_note=note)
                        if res.get("ok"):
                            st.info(res["message"])
                            st.rerun()
                        else:
                            st.error(res.get("error", "Rejection failed."))

    st.divider()
    _render_reorder_suggestions_section("staff")
    st.divider()
    st.subheader("📋 All Orders History")
    all_orders = list_orders()
    if not all_orders:
        st.info("No orders saved yet.")
    else:
        summary_df = pd.DataFrame(
            [
                {
                    "Order ID": o["order_id"],
                    "Customer": f"{o['customer_name']} ({o['customer_id']})",
                    "Status": o["status"],
                    "Total": f"₹{o['total_amount']:,.2f}",
                    "Reason / Notes": o["reason"],
                    "Created At": o["created_at"],
                }
                for o in all_orders
            ]
        )
        st.dataframe(summary_df, width="stretch", hide_index=True)


def _render_reorder_suggestions_section(key_prefix: str) -> None:
    st.markdown("#### ⚠️ Low-Stock Reorder Suggestions")
    c_th, c_tg, _ = st.columns([1, 1, 3])
    threshold = int(
        c_th.number_input("Alert threshold (cases)", min_value=1, max_value=100, value=10, key=f"th_{key_prefix}")
    )
    target = int(
        c_tg.number_input(
            "Target stock (cases)",
            min_value=threshold + 1,
            max_value=500,
            value=max(25, threshold + 5),
            key=f"tg_{key_prefix}",
        )
    )
    reorder_res = get_low_stock_reorder_suggestions(threshold_cases=threshold, target_cases=target)
    suggestions = reorder_res.get("suggestions", [])
    if not suggestions:
        st.success(f"All products are above {threshold} cases.")
    else:
        r_df = pd.DataFrame(
            [
                {
                    "Urgency": s["urgency"],
                    "SKU": s["sku"],
                    "Product": s["product_name"],
                    "Current Stock": f"{s['stock_cases']:g} cs ({s['stock_pieces']} pcs)",
                    "Reorder Qty": f"{s['suggested_reorder_cases']} cs ({s['suggested_reorder_pieces']} pcs)",
                    "Est. Value": f"₹{s['estimated_restock_value']:,.2f}",
                }
                for s in suggestions
            ]
        )
        st.dataframe(r_df, width="stretch", hide_index=True)


def _render_erp_and_logs_tab() -> None:
    st.subheader("📦 Live ERP Tables & Audit Logs")
    _render_reorder_suggestions_section("erp")
    st.divider()
    with get_connection() as conn:
        prod_rows = [dict(r) for r in conn.execute("SELECT * FROM products ORDER BY sku").fetchall()]
        cust_rows = [dict(r) for r in conn.execute("SELECT * FROM customers ORDER BY id").fetchall()]

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("#### Products")
        st.dataframe(pd.DataFrame(prod_rows), width="stretch", hide_index=True)
    with col2:
        st.markdown("#### Customers")
        st.dataframe(pd.DataFrame(cust_rows), width="stretch", hide_index=True)

    st.divider()
    st.markdown("#### Tool Call Audit Log (Newest First)")
    logs = get_tool_logs(limit=100)
    if not logs:
        st.info("No tool calls logged yet.")
    else:
        logs_df = pd.DataFrame(
            [
                {
                    "ID": l["id"],
                    "Timestamp": l["timestamp"],
                    "Customer": l["customer_id"],
                    "Tool": l["tool_name"],
                    "Success": bool(l["success"]),
                    "Inputs": l["inputs_json"],
                    "Result": l["result_json"],
                }
                for l in logs
            ]
        )
        st.dataframe(logs_df, width="stretch", hide_index=True)


def main() -> None:
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)
    st.title("📦 Distribution ERP — Order Desk Assistant")
    st.caption("AI order intake with deterministic Python stock, pricing, scheme, and credit enforcement.")

    cust_id, cust_name, api_key, model_name = _render_sidebar()
    session = _get_or_create_session(cust_id, cust_name)
    pending_count = len(list_pending_orders())

    _render_kpi_strip(cust_id, session, pending_count)
    st.divider()

    approval_label = f"🛡️ Staff Approval Screen ({pending_count})" if pending_count else "🛡️ Staff Approval Screen"
    view = st.radio(
        "Navigation",
        options=["💬 Order Desk Chat", approval_label, "📊 ERP Data & Tool Logs"],
        horizontal=True,
        label_visibility="collapsed",
    )

    if view == "💬 Order Desk Chat":
        session, clicked_sample, chat_col = _render_chat_tab(cust_id, cust_name, api_key)
        typed_prompt = st.chat_input(f"Message as {cust_name}...")
        active_prompt = typed_prompt or clicked_sample
        if active_prompt:
            with chat_col:
                _submit_chat_prompt(session, active_prompt, api_key, model_name)
            st.rerun()
    elif view == approval_label:
        _render_approval_tab()
    else:
        _render_erp_and_logs_tab()


if __name__ == "__main__":
    main()
