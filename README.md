# Distribution ERP — Order Desk Assistant

An AI-powered order intake assistant for a tea, detergent, biscuit, and cooking oil distributor. Shop owners send casual English or Hinglish chat messages, and the assistant turns them into validated ERP sales orders while deterministic Python + SQLite code enforces all stock, pricing, scheme, credit, overdue, privacy, and approval rules.

---

## How It Works

1. **UI (`app.py`):** Streamlit app with a customer login dropdown, **Order Desk Chat** (pinned bottom chat bar, live **Current Order Draft** panel with **Confirm Order / Cancel Draft** buttons, clickable pack-size/stock quick replies, plus **Voice Note & Photo Order** inputs), **Staff Approval Screen** (with **Low-Stock Reorder Suggestions**), and **ERP Data & Tool Logs** viewer.
2. **LLM Tool-Calling Agent (`agent.py`):** Parses messy English and Hinglish (`peti` = cases, `chai` = tea, `tel` = oil), transcribes voice notes via Groq Whisper (`whisper-large-v3-turbo`), reads handwritten order photos via Groq Vision (`qwen/qwen3.8-27b`), asks for clarification when pack sizes are ambiguous (never guesses), refuses cross-customer data requests or fake discount overrides, and calls Python tools. **The LLM never performs math or applies business rules.**
3. **Deterministic ERP Engine (`erp_engine.py`):** Executes all rules in Python:
   * **Pricing & Scheme:** `pieces × price_per_piece`, minus customer `%` discount (no GST), plus an extra **2% scheme** on any SKU with `>= 10` cases.
   * **Stock:** Rejects overselling and offers exact available stock.
   * **Rule Priority:** `oldest_unpaid_days > 45` → `On hold` (highest priority) → else `outstanding + total > credit_limit` → `Needs approval` → else `Confirmed`.
   * **Idempotency & Side Effects:** Orders use a unique `idempotency_key` so confirming twice never creates duplicate records. Only `Confirmed` or staff-`Approved` orders deduct stock and increase `outstanding` (staff approval re-checks live stock first). Every tool call and error is recorded in `tool_logs`.
   * **Low-Stock Reorder Suggestions (v2):** Flags SKUs at or below the configurable case threshold (`CRITICAL` / `HIGH` / `MEDIUM`) with suggested reorder cases, pieces, and estimated restock value.
4. **Database (`db.py`):** SQLite schema (`products`, `customers`, `orders`, `order_items`, `tool_logs`) seeded with the 8 products (`S01`–`S08`) and 3 customers (`C01`–`C03`), plus `reset_db()`.

---

## LLM Choice & Why

* **Chosen LLM:** **Groq API (`qwen/qwen3.8-27b`)** (also tested on `openai/gpt-oss-20b`).
* **Why:** Free-tier access (zero spend), sub-second inference, native OpenAI-compatible tool/function calling, and strong understanding of mixed English + Hinglish order phrasing. Keeping all calculations and rule enforcement in Python means the model only needs to handle language understanding and tool selection.

---

## Setup on a Fresh Computer

```bash
# 1. Clone the repository and enter the folder
git clone <your-repo-url>
cd "ORDER ASSISTANT"

# 2. Create a virtual environment and install dependencies
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate
pip install -r requirements.txt

# 3. Configure your free Groq API key (never commit .env)
cp .env.example .env   # On Windows PowerShell: Copy-Item .env.example .env
# Edit .env and set GROQ_API_KEY=your_actual_groq_key

# 4. Initialize the SQLite database with seed data
python db.py

# 5. Run automated tests (no LLM calls)
pytest -v

# 6. Launch the app
streamlit run app.py
```

---

## Testing & Verification

* **Automated Rules & Agent Unit Tests (one command, no LLM):** `pytest -v` — **15 / 15 tests passing** (`tests/test_erp_rules.py`, `tests/test_agent_unit.py`).
* **15 Live Conversation Scenarios (8 mandatory + 7 custom):** Documented in [`TEST_RESULTS.md`](TEST_RESULTS.md) (**15 / 15 verified PASS**).

---

## What Doesn't Work Yet / Known Limitations

* **Free-tier API rate limits:** Groq's free tier enforces `8,000 TPM` and `100 RPD` per model; rapid back-to-back test bursts can hit `429` rate limits (resolved during testing by pacing requests and switching from `openai/gpt-oss-20b` to `qwen/qwen3.8-27b`; any API failure is caught safely without saving partial orders).
* **Handwritten photo accuracy:** Very messy handwriting or blurry low-light photos can still need customer confirmation; the assistant always shows a draft before saving.
* **Local SQLite storage:** Suitable for single-instance demos; multi-staff production deployment would require PostgreSQL and user authentication.

---

## Where AI Tools Were Used

An AI coding assistant was used to scaffold the SQLite schema, Python business rules engine, Streamlit UI, unit tests, and 15-scenario test runner. Every module, business rule, edge case, prompt rule, and test failure (such as Groq model deprecations, rate-limit handling, and draft-vs-confirmed UI badges) was manually reviewed, tested, and verified locally.

---

## What I Would Do Next

1. Connect a **WhatsApp Business API** webhook so shopkeepers can send text, voice notes, and order photos directly from WhatsApp.
2. Add **multi-language Hinglish/regional audio tuning** and purchase-order export for low-stock reorders.
3. Migrate SQLite to **PostgreSQL** with staff login roles and automated **overdue payment alerts**.
