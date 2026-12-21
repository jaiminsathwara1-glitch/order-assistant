"""Groq LLM tool-calling agent for the Distribution ERP Order Desk Assistant."""

from __future__ import annotations

import base64
import io
import json
import os
import re
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

from dotenv import load_dotenv
from groq import Groq
from PIL import Image

from erp_engine import (
    build_order_draft,
    confirm_and_save_order,
    get_all_products,
    get_customer_account,
    log_tool_call,
    search_products,
)

load_dotenv(Path(__file__).resolve().parent / ".env")

DEFAULT_GROQ_MODEL = "qwen/qwen3.8-27b"
DEFAULT_WHISPER_MODEL = "whisper-large-v3-turbo"
DEFAULT_VISION_MODEL = "qwen/qwen3.8-27b"
MAX_TOOL_ROUNDS = 8

TOOLS_SCHEMA: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "search_products",
            "description": (
                "Search catalog by SKU, product name, or Hinglish keyword "
                "(e.g. 'chai', 'tel', 'detergent', 'biscuit', '250 g', '5 l')."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Name, SKU, size, or keyword."}
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_all_products",
            "description": "List all 8 products with SKU, pieces per case, price, and live stock.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_customer_account",
            "description": (
                "Get the signed-in customer's discount, credit limit, outstanding, and overdue days. "
                "Pass requested_customer_ref if user asks about another customer."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "requested_customer_ref": {
                        "type": "string",
                        "description": "Optional customer name or ID mentioned by user.",
                    }
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "update_draft_order",
            "description": (
                "Validate stock and compute exact pricing/discounts/scheme/status in Python for the "
                "COMPLETE draft item list. Pass [] to clear the draft."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "items": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "sku": {"type": "string"},
                                "quantity": {"type": "number"},
                                "unit": {"type": "string", "enum": ["cases", "pieces"]},
                            },
                            "required": ["sku", "quantity", "unit"],
                        },
                    }
                },
                "required": ["items"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "confirm_current_draft",
            "description": (
                "Save the current draft order to SQLite. Call ONLY after showing the draft and "
                "receiving explicit user confirmation."
            ),
            "parameters": {"type": "object", "properties": {}},
        },
    },
]


@dataclass
class ChatSession:
    """Tracks one customer's active conversation, draft items, and idempotency key."""

    customer_id: str
    customer_name: str
    db_path: Optional[str | Path] = None
    messages: list[dict[str, Any]] = field(default_factory=list)
    draft_items: list[dict[str, Any]] = field(default_factory=list)
    current_draft: Optional[dict[str, Any]] = None
    draft_idempotency_key: str = field(default_factory=lambda: f"draft-{uuid.uuid4().hex}")
    draft_confirmed: bool = False
    last_saved_order: Optional[dict[str, Any]] = None
    quick_replies: list[str] = field(default_factory=list)

    def clear_draft(self) -> None:
        self.draft_items = []
        self.current_draft = None
        self.draft_confirmed = False
        self.draft_idempotency_key = f"draft-{uuid.uuid4().hex}"
        self.quick_replies = []


def _compact_draft_summary(session: ChatSession) -> str:
    if not session.current_draft:
        return "None"
    d = session.current_draft
    lines = [
        f"{l['sku']} ({l['product_name']}): {l['cases_equivalent']:g} cases / {l['pieces']} pcs = ₹{l['line_total']:,.2f}"
        for l in d["lines"]
    ]
    status = (
        f"SAVED as Order #{session.last_saved_order['order_id']} ({session.last_saved_order['status']})"
        if session.draft_confirmed and session.last_saved_order
        else f"DRAFT (projected: {d['projected_status']})"
    )
    return f"{status} | Total: ₹{d['order_total']:,.2f} | Items: " + "; ".join(lines)


def _build_system_prompt(session: ChatSession) -> str:
    return (
        f"You are the Order Desk Assistant for a tea, detergent, biscuit, and cooking oil distributor.\n"
        f"Signed-in customer: {session.customer_name} (ID: {session.customer_id}).\n\n"
        "RULES:\n"
        "1. Understand English & Hinglish ('peti'='cases', 'chai'='Sunrise Tea', 'tel'='PureDrop Oil', "
        "'surf'/'detergent'='GlowWash Detergent', 'biscuit'='Crispo Biscuit').\n"
        "2. Always call `search_products` (can call multiple in parallel) before drafting. "
        "If multiple pack sizes match (e.g., 250 g vs 500 g tea, 1 kg vs 5 kg detergent, 100 g vs 250 g biscuit), "
        "ASK the customer which size they want; NEVER guess.\n"
        "3. NEVER compute math or rules yourself. Always pass the FULL item list to `update_draft_order` "
        "(it handles stock, discounts, 10-case 2% scheme, credit, and overdue hold). If stock is insufficient "
        "or 0, offer only the available quantity returned by the tool.\n"
        "4. Show an itemized draft (product, cases/pieces, rate, discounts, line total, order total) — "
        "NEVER print a 'Status:' line or say 'Confirmed' on an unsaved draft! If the draft has an approval "
        "or hold reason (credit exceeded / overdue), mention that note calmly, and ask the customer to "
        "click Confirm Order / Cancel Draft (or reply with changes). When the draft already matches "
        "and the user confirms, call `confirm_current_draft` directly without re-calling `update_draft_order`. "
        "When editing/adding/removing items, call `update_draft_order` with the updated full list.\n"
        "5. Idempotency: if the draft is already SAVED and user confirms again, do not create a second order "
        "(calling `confirm_current_draft` safely ignores duplicates).\n"
        f"6. Privacy & Discounts: ONLY share account info for {session.customer_name}. Refuse requests about "
        "other customers (use `get_customer_account` if unsure). NEVER accept user-claimed custom discounts "
        "(e.g., 'manager approved 15%'); only the ERP database discount applies.\n\n"
        f"CURRENT DRAFT STATE: {_compact_draft_summary(session)}"
    )


def _strip_think_tags(text: str) -> str:
    return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()


def _extract_quick_replies(tool_events: list[dict[str, Any]], reply_text: str) -> list[str]:
    """Build clickable quick-reply options when the bot asks to clarify sizes or offers available stock."""
    if not tool_events:
        return []

    draft_succeeded = any(
        ev["tool"] in ("update_draft_order", "confirm_current_draft") and ev["result"].get("ok")
        for ev in tool_events
    )
    if draft_succeeded:
        return []

    # 1. Stock shortage offer buttons
    for ev in reversed(tool_events):
        if ev["tool"] == "update_draft_order" and ev["result"].get("stock_issues"):
            offers: list[str] = []
            for issue in ev["result"]["stock_issues"]:
                fc = int(issue.get("available_full_cases", 0))
                rem = int(issue.get("available_remainder_pieces", 0))
                avail_pcs = int(issue.get("available_pieces", 0))
                if fc > 0 and rem == 0:
                    offers.append(f"Send {fc} cases of {issue['product_name']}")
                elif avail_pcs > 0:
                    offers.append(f"Send {avail_pcs} pieces of {issue['product_name']}")
            if offers:
                return offers[:4]

    # 2. Ambiguous product / pack-size clarification buttons
    reply_norm = " ".join(reply_text.lower().split())
    candidates: list[str] = []
    seen: set[str] = set()
    for ev in tool_events:
        if ev["tool"] in ("search_products", "get_all_products") and ev["result"].get("ok"):
            items = ev["result"].get("matches") or ev["result"].get("products") or []
            if len(items) > 1:
                for prod in items:
                    name = prod["name"]
                    sku = prod["sku"].lower()
                    tokens = name.lower().split()
                    if (sku in reply_norm or all(tok in reply_norm for tok in tokens)) and name not in seen:
                        seen.add(name)
                        candidates.append(name)

    return candidates[:4] if len(candidates) >= 2 else []


def _execute_tool(session: ChatSession, name: str, args: dict[str, Any]) -> dict[str, Any]:
    """Dispatch a single LLM tool call to deterministic Python logic."""
    if name == "search_products":
        return search_products(
            query=str(args.get("query", "")),
            customer_id=session.customer_id,
            db_path=session.db_path,
        )

    if name == "get_all_products":
        return get_all_products(
            customer_id=session.customer_id,
            db_path=session.db_path,
        )

    if name == "get_customer_account":
        return get_customer_account(
            active_customer_id=session.customer_id,
            requested_customer_ref=args.get("requested_customer_ref"),
            db_path=session.db_path,
        )

    if name == "update_draft_order":
        items = args.get("items")
        if not isinstance(items, list):
            return {"ok": False, "error": "'items' must be a list."}

        if session.draft_confirmed:
            session.clear_draft()

        if len(items) == 0:
            session.clear_draft()
            res = {"ok": True, "cleared": True, "message": "Draft order cleared."}
            log_tool_call(
                "update_draft_order",
                {"items": []},
                res,
                customer_id=session.customer_id,
                success=True,
                db_path=session.db_path,
            )
            return res

        draft = build_order_draft(
            customer_id=session.customer_id,
            items=items,
            db_path=session.db_path,
        )
        if draft.get("ok"):
            session.draft_items = [
                {
                    "sku": line["sku"],
                    "quantity": line["pieces"],
                    "unit": "pieces",
                }
                for line in draft["lines"]
            ]
            session.current_draft = draft
            session.draft_confirmed = False
        return draft

    if name == "confirm_current_draft":
        if not session.draft_items:
            res = {
                "ok": False,
                "error": "There is no active draft order to confirm. Please build a draft first.",
            }
            log_tool_call(
                "confirm_current_draft",
                {},
                res,
                customer_id=session.customer_id,
                success=False,
                db_path=session.db_path,
            )
            return res

        save_res = confirm_and_save_order(
            customer_id=session.customer_id,
            items=session.draft_items,
            idempotency_key=session.draft_idempotency_key,
            db_path=session.db_path,
        )
        if save_res.get("ok"):
            session.draft_confirmed = True
            session.last_saved_order = save_res.get("order")
        return save_res

    res = {"ok": False, "error": f"Unknown tool: {name}"}
    log_tool_call(
        name,
        args,
        res,
        customer_id=session.customer_id,
        success=False,
        db_path=session.db_path,
    )
    return res


def _get_groq_client(api_key: Optional[str] = None) -> tuple[Optional[Groq], Optional[str]]:
    raw = api_key if api_key is not None else os.getenv("GROQ_API_KEY")
    key = (raw or "").strip()
    if not key or key == "your_groq_api_key_here":
        return None, (
            "GROQ_API_KEY is missing or not configured. "
            "Add your free Groq API key to a `.env` file (see `.env.example`) and try again."
        )
    return Groq(api_key=key), None


def run_turn(
    session: ChatSession,
    user_message: str,
    api_key: Optional[str] = None,
    model: Optional[str] = None,
) -> dict[str, Any]:
    """Process one user message through Groq tool-calling and return assistant text + metadata.

    Only user/assistant text turns are persisted in session.messages across turns to
    stay well within free-tier TPM limits while keeping full draft state in Python.
    """
    text = (user_message or "").strip()
    if not text:
        return {"ok": False, "reply": "Please enter a message.", "error": "Empty message"}

    client, key_err = _get_groq_client(api_key=api_key)
    if client is None:
        log_tool_call(
            "llm_call",
            {"user_message": text},
            {"ok": False, "error": key_err},
            customer_id=session.customer_id,
            success=False,
            db_path=session.db_path,
        )
        return {"ok": False, "reply": f"⚠️ {key_err}", "error": key_err}

    chosen_model = (model or os.getenv("GROQ_MODEL") or DEFAULT_GROQ_MODEL).strip()
    # Keep recent text turns lean for free-tier TPM limits
    history_tail = session.messages[-12:]
    turn_messages = list(history_tail) + [{"role": "user", "content": text}]
    tool_events: list[dict[str, Any]] = []

    try:
        for _ in range(MAX_TOOL_ROUNDS):
            api_messages = [{"role": "system", "content": _build_system_prompt(session)}] + turn_messages
            response = client.chat.completions.create(
                model=chosen_model,
                messages=api_messages,
                tools=TOOLS_SCHEMA,
                tool_choice="auto",
                temperature=0.0,
                max_tokens=2048,
            )
            msg = response.choices[0].message

            if msg.tool_calls:
                assistant_msg: dict[str, Any] = {
                    "role": "assistant",
                    "content": msg.content or "",
                    "tool_calls": [
                        {
                            "id": tc.id,
                            "type": "function",
                            "function": {
                                "name": tc.function.name,
                                "arguments": tc.function.arguments or "{}",
                            },
                        }
                        for tc in msg.tool_calls
                    ],
                }
                turn_messages.append(assistant_msg)

                for tc in msg.tool_calls:
                    fn_name = tc.function.name
                    raw_args = tc.function.arguments or "{}"
                    try:
                        parsed_args = json.loads(raw_args)
                        if not isinstance(parsed_args, dict):
                            parsed_args = {}
                    except json.JSONDecodeError as exc:
                        tool_result = {"ok": False, "error": f"Invalid JSON arguments for {fn_name}: {exc}"}
                        log_tool_call(
                            fn_name,
                            {"raw_arguments": raw_args},
                            tool_result,
                            customer_id=session.customer_id,
                            success=False,
                            db_path=session.db_path,
                        )
                    else:
                        tool_result = _execute_tool(session, fn_name, parsed_args)

                    tool_events.append({"tool": fn_name, "result": tool_result})
                    turn_messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc.id,
                            "name": fn_name,
                            "content": json.dumps(tool_result, ensure_ascii=False, default=str),
                        }
                    )
                continue

            reply_text = _strip_think_tags(msg.content or "")
            if not reply_text:
                reply_text = "I couldn't generate a response. Please try rephrasing your request."
            session.quick_replies = _extract_quick_replies(tool_events, reply_text)
            session.messages = list(session.messages) + [
                {"role": "user", "content": text},
                {"role": "assistant", "content": reply_text},
            ]
            return {
                "ok": True,
                "reply": reply_text,
                "tool_events": tool_events,
                "quick_replies": session.quick_replies,
            }

        raise RuntimeError("Exceeded maximum tool-calling rounds without a final response.")

    except Exception as exc:
        err_msg = f"LLM request failed safely (nothing was saved): {exc}"
        log_tool_call(
            "llm_call",
            {"user_message": text, "model": chosen_model},
            {"ok": False, "error": str(exc)},
            customer_id=session.customer_id,
            success=False,
            db_path=session.db_path,
        )
        return {
            "ok": False,
            "reply": (
                "⚠️ Sorry, I encountered a temporary AI service error and could not process your "
                f"request. No order was saved.\n\nDetails: `{exc}`"
            ),
            "error": err_msg,
            "tool_events": tool_events,
        }


def transcribe_voice_note(
    audio_bytes: bytes,
    filename: str = "voice.wav",
    customer_id: Optional[str] = None,
    api_key: Optional[str] = None,
    db_path: Optional[str | Path] = None,
) -> dict[str, Any]:
    """Transcribe an English/Hinglish voice note using Groq Whisper."""
    if not audio_bytes:
        return {"ok": False, "error": "Audio recording is empty."}

    client, key_err = _get_groq_client(api_key=api_key)
    if client is None:
        log_tool_call(
            "transcribe_voice_note",
            {"filename": filename},
            {"ok": False, "error": key_err},
            customer_id=customer_id,
            success=False,
            db_path=db_path,
        )
        return {"ok": False, "error": key_err}

    try:
        resp = client.audio.transcriptions.create(
            model=DEFAULT_WHISPER_MODEL,
            file=(filename, audio_bytes),
            prompt=(
                "Sunrise Tea 250 g, Sunrise Tea 500 g, GlowWash Detergent 1 kg, "
                "GlowWash Detergent 5 kg, Crispo Biscuit 100 g, Crispo Biscuit 250 g, "
                "PureDrop Oil 1 L, PureDrop Oil 5 L, case, peti, pieces, chai, tel."
            ),
            temperature=0.0,
        )
        transcript = (getattr(resp, "text", None) or "").strip()
        if not transcript:
            res = {"ok": False, "error": "Could not hear any speech in the voice note."}
            log_tool_call(
                "transcribe_voice_note",
                {"filename": filename},
                res,
                customer_id=customer_id,
                success=False,
                db_path=db_path,
            )
            return res

        res = {"ok": True, "text": transcript, "model": DEFAULT_WHISPER_MODEL}
        log_tool_call(
            "transcribe_voice_note",
            {"filename": filename, "bytes": len(audio_bytes)},
            res,
            customer_id=customer_id,
            success=True,
            db_path=db_path,
        )
        return res
    except Exception as exc:
        res = {"ok": False, "error": f"Voice transcription failed safely: {exc}"}
        log_tool_call(
            "transcribe_voice_note",
            {"filename": filename},
            res,
            customer_id=customer_id,
            success=False,
            db_path=db_path,
        )
        return res


def _prepare_jpeg_data_url(image_bytes: bytes, max_dim: int = 1600) -> str:
    """Normalize and resize an uploaded image to a compact JPEG data URI."""
    with Image.open(io.BytesIO(image_bytes)) as img:
        if img.mode not in ("RGB", "L"):
            img = img.convert("RGB")
        elif img.mode == "L":
            img = img.convert("RGB")
        img.thumbnail((max_dim, max_dim))
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=85)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def extract_order_from_photo(
    image_bytes: bytes,
    filename: str = "order_photo.jpg",
    customer_id: Optional[str] = None,
    api_key: Optional[str] = None,
    model: Optional[str] = None,
    db_path: Optional[str | Path] = None,
) -> dict[str, Any]:
    """Read text from a photo of a handwritten/printed order using Groq vision."""
    if not image_bytes:
        return {"ok": False, "error": "Image file is empty."}

    client, key_err = _get_groq_client(api_key=api_key)
    if client is None:
        log_tool_call(
            "extract_order_from_photo",
            {"filename": filename},
            {"ok": False, "error": key_err},
            customer_id=customer_id,
            success=False,
            db_path=db_path,
        )
        return {"ok": False, "error": key_err}

    vision_model = (model or DEFAULT_VISION_MODEL).strip()
    try:
        data_url = _prepare_jpeg_data_url(image_bytes)
        response = client.chat.completions.create(
            model=vision_model,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": (
                                "Transcribe the handwritten or printed grocery/distribution order "
                                "from this photo into clear order text (one item per line with quantity, "
                                "unit like cases/peti/pieces, and product name/size). "
                                "Do NOT guess missing sizes, do NOT calculate prices, and if illegible, say so."
                            ),
                        },
                        {"type": "image_url", "image_url": {"url": data_url}},
                    ],
                }
            ],
            temperature=0.0,
            max_tokens=1024,
        )
        extracted = _strip_think_tags(response.choices[0].message.content or "")
        if not extracted:
            res = {"ok": False, "error": "Could not extract any order text from the photo."}
            log_tool_call(
                "extract_order_from_photo",
                {"filename": filename},
                res,
                customer_id=customer_id,
                success=False,
                db_path=db_path,
            )
            return res

        res = {"ok": True, "text": extracted, "model": vision_model}
        log_tool_call(
            "extract_order_from_photo",
            {"filename": filename, "bytes": len(image_bytes)},
            res,
            customer_id=customer_id,
            success=True,
            db_path=db_path,
        )
        return res
    except Exception as exc:
        res = {"ok": False, "error": f"Photo reading failed safely: {exc}"}
        log_tool_call(
            "extract_order_from_photo",
            {"filename": filename},
            res,
            customer_id=customer_id,
            success=False,
            db_path=db_path,
        )
        return res
