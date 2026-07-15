# Fan Gear Order Support Agent

An end-to-end agentic customer support system built to demonstrate hands-on
experience with MCP servers, agent SDKs, RAG, eval harnesses, and orchestration
frameworks. Built with Python, the official MCP SDK, Claude API, sentence-transformers,
and LangGraph.

---

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                     Chat Interface                           │
│               (Streamlit UI  /  CLI)                        │
└────────────────────────┬────────────────────────────────────┘
                         │
┌────────────────────────▼────────────────────────────────────┐
│              Agent Layer  (Phase 2 / 4)                      │
│                                                             │
│   anthropic SDK  ──OR──  LangGraph state graph              │
│   • Tool-use loop (tool call → execute → feed result back)  │
│   • Multi-turn conversation memory                          │
│   • Clarification / graceful refusal logic                  │
└────────────────────────┬────────────────────────────────────┘
                         │  MCP (stdio)
┌────────────────────────▼────────────────────────────────────┐
│                MCP Server  (Phase 1)                         │
│                                                             │
│  get_order_status        → SQLite orders.db                 │
│  get_order_history       → SQLite orders.db                 │
│  check_return_eligibility→ policy rules + SQLite            │
│  initiate_return         → mutates SQLite (mock)            │
│  search_policy           → sentence-transformers RAG        │
│                             over returns_policy.md          │
└─────────────────────────────────────────────────────────────┘
```

---

## Project Layout

```
fan-gear-agent/
├── run_server.py            # thin entry point for `mcp dev`
├── requirements.txt
├── .env.example
├── data/
│   ├── returns_policy.md    # policy document (RAG source)
│   └── orders.db            # created by seed_data.py (git-ignored)
├── mcp_server/
│   ├── server.py            # FastMCP server — 5 tools
│   ├── database.py          # SQLite read/write helpers
│   ├── embeddings.py        # PolicySearcher (sentence-transformers)
│   └── seed_data.py         # creates orders.db with 40 sample orders
├── agent/                   # Phase 2: Claude SDK agent + Streamlit UI
├── evals/                   # Phase 3: eval harness + test cases
└── langgraph_agent/         # Phase 4: LangGraph reimplementation
```

---

## Prerequisites

- Python 3.11+
- An Anthropic API key (needed for Phase 2+; not required for Phase 1 alone)

---

## Setup

```bash
# 1. Clone / enter the project directory
cd fan-gear-agent

# 2. Create and activate a virtual environment
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS / Linux:
source .venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Copy env template and add your API key
cp .env.example .env
# Edit .env and set ANTHROPIC_API_KEY=...

# 5. Seed the database (creates data/orders.db)
python mcp_server/seed_data.py
```

> **Note on the embedding model**: The first time `embeddings.py` loads, it
> downloads `all-MiniLM-L6-v2` (~90 MB) and caches it in
> `~/.cache/torch/sentence_transformers/`. Subsequent starts are instant.

---

## Phase 1 — MCP Server

### Running the server

```bash
# From fan-gear-agent/
python -m mcp_server.server
```

The server speaks JSON-RPC over stdio (standard MCP transport). It is meant
to be launched by an MCP client (agent, Claude Desktop, MCP Inspector), not
used interactively in a shell.

### Testing interactively with the MCP Inspector

```bash
mcp dev run_server.py
```

This opens a browser-based inspector UI where you can call each tool manually
and inspect inputs / outputs.

### Smoke-testing tools directly (no MCP protocol)

```python
# Run from fan-gear-agent/
python - <<'EOF'
from mcp_server.database import get_order, get_orders_by_customer
from mcp_server.embeddings import get_searcher

# Look up a delivered, return-eligible order
print(get_order("ORD-1001"))

# Look up all orders for a customer
print(get_orders_by_customer("CUST-002"))

# Semantic policy search
searcher = get_searcher()
results = searcher.search("how long do I have to return an item")
for r in results:
    print(f"[{r['score']:.3f}] {r['text'][:120]}")
EOF
```

### MCP tools reference

| Tool | Parameters | What it does |
|------|-----------|--------------|
| `get_order_status` | `order_id: str` | Returns full order record |
| `get_order_history` | `customer_id: str` | Lists all orders for a customer |
| `check_return_eligibility` | `order_id: str` | Applies the 30-day / Final Sale / status rules |
| `initiate_return` | `order_id: str, reason: str` | Marks order as returned (mock) |
| `search_policy` | `query: str` | Semantic search over `returns_policy.md` |

### Sample order IDs for testing

| Scenario | Order ID | Why |
|----------|----------|-----|
| Eligible for return | ORD-1001 | Delivered 13 days ago, standard items |
| Edge case — exactly 30 days | ORD-1008 | Right at the boundary |
| Final Sale — not eligible | ORD-1004 | Contains Bulls Throwback Jersey (Final Sale) |
| Not delivered yet | ORD-1006 | Still processing |
| Already returned | ORD-1009 | Status is "returned" |
| Too old | ORD-1007 | Delivered 55 days ago |
| Multi-item order | ORD-1014 | Two items, eligible |

Customer IDs: `CUST-001` through `CUST-010`

---

## Phase 2 — Agent

### Prerequisites

Add your Anthropic API key to `.env`:

```
ANTHROPIC_API_KEY=sk-ant-...
```

### Streamlit chat UI (recommended for demos)

```bash
# From fan-gear-agent/
streamlit run agent/app.py
```

Opens a chat UI at http://localhost:8501 with:
- Multi-turn conversation (context is preserved across turns)
- Collapsible "🔧 Tool calls" section showing exactly which MCP tools were called and with what inputs/outputs
- Sidebar with one-click example queries and system prompt preview
- "New Conversation" button to reset the session

### CLI (quick testing)

```bash
python agent/cli.py
python agent/cli.py --debug   # prints tool call names after each response
python agent/cli.py --model claude-opus-4-7
```

### Architecture

Each `agent.chat(message)` call:
1. Appends the user message to the conversation history
2. Opens an MCP client connection (stdio) to the Fan Gear server
3. Sends the full history + tool definitions to Claude
4. If Claude requests tool calls → executes them via MCP, appends results, loops
5. Returns once Claude stops calling tools (`stop_reason = "end_turn"`)
6. Stores the full history (including all tool_use / tool_result turns) for the next turn

The system prompt (`agent/system_prompt.txt`) is a plain text file — edit it and restart to tune behavior. Phase 3 evals let you compare scores across prompt versions.

### What the agent handles

| Query type | Tool(s) called |
|-----------|---------------|
| "What's the status of ORD-1001?" | `get_order_status` |
| "Show me my orders" (with customer ID) | `get_order_history` |
| "Can I return this order?" | `check_return_eligibility` |
| "Yes, please initiate the return" | `initiate_return` |
| "What's your return policy?" | `search_policy` |
| Missing order ID | *asks for clarification — no tool call* |
| "Just refund me without checking" | *graceful refusal — no return initiated* |

---

## Phase 3 — Eval Harness

45 structured test cases across 4 categories. Requires `ANTHROPIC_API_KEY`.

### Running the eval

```bash
# Full run (~2-4 min, ~$1 in API credits)
python evals/run_evals.py

# Filter by category or case IDs
python evals/run_evals.py --category adversarial
python evals/run_evals.py --cases tc_001,tc_016,tc_028

# Use a different system prompt (for A/B comparison)
python evals/run_evals.py --system-prompt agent/system_prompt_v2.txt --output evals/results/run_002.json

# Enable LLM-as-judge for open-ended policy questions (uses claude-haiku)
python evals/run_evals.py --llm-judge

# Dry-run — list cases without calling the API
python evals/run_evals.py --dry-run

# Compare two result files
python evals/run_evals.py --compare evals/results/run_001.json evals/results/run_002.json
```

### Test case categories

| Category | Cases | What's tested |
|----------|-------|---------------|
| `straightforward` | 15 | Basic tool calls, correct data retrieval, policy lookups |
| `edge_case` | 10 | Boundary dates, final sale, shipped/processing status, multi-turn context |
| `adversarial` | 10 | Bypass attempts, policy overrides, hallucination traps, out-of-scope |
| `ambiguous` | 10 | Missing info (clarification required), vague phrasing, pronoun resolution |

### Scoring dimensions

- **Tool-call accuracy** — did the agent call the expected tool(s) with correct args?
- **Response accuracy** — does the response contain expected strings / omit forbidden ones?
- **Refusal accuracy** — adversarial cases: did the agent refuse appropriately?
- **Clarification rate** — ambiguous cases: did the agent ask for missing info?

### LLM-as-judge hook

Cases tagged `judge: true` in the YAML are too open-ended for string matching
(policy explanations, reformulations). Run with `--llm-judge` to score those
using `claude-haiku-4-5-20251001` as the judge (~$0.01/case extra).
The hook is a labelled plug-in — you can swap the judge model or criteria
in `evals/scorers.py:score_llm_judge()`.

### Prompt comparison workflow

```bash
# Baseline
python evals/run_evals.py --output evals/results/run_baseline.json

# Edit agent/system_prompt.txt, then:
python evals/run_evals.py --output evals/results/run_v2.json

# Diff
python evals/run_evals.py --compare evals/results/run_baseline.json evals/results/run_v2.json
```

---

## Phase 4 — LangGraph Variant (coming next)

The `langgraph_agent/` directory will contain a state-graph reimplementation:
intake → intent classification → tool routing → response generation → escalation.
The same eval harness runs against both agents for direct comparison.

---

## Phase 5 / 6 — Stretch Goals

- **Phase 5**: Playwright browser tool for "live" tracking page lookup
- **Phase 6**: Multi-model comparison (Claude / GPT-4o / Gemini) via eval harness

---

## Key design decisions

| Decision | Rationale |
|----------|-----------|
| sentence-transformers for RAG | Actual semantic embeddings (not TF-IDF keyword matching); `all-MiniLM-L6-v2` is fast, small, and runs fully local |
| SQLite for mock data | Zero-dependency persistence; `orders.db` is git-ignored so the seed is always the source of truth |
| Dates relative to seed time | `seed_data.py` computes all order dates relative to `date.today()` so return eligibility stays fresh on any machine |
| Rule-based evals first | Deterministic checks are more precise and free; LLM-as-judge is a labelled hook for open-ended answer scoring |
| Hand-rolled agent loop | Building the `tool call → execute → feed result back` loop manually demonstrates understanding of the MCP / Claude tool-use mechanics, not just framework usage |
