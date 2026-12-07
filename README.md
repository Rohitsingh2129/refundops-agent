# HomeNest refund agent

A customer-support agent that handles refund requests end to end. It reads the complaint, looks up the order, finds the policy that applies, issues the refund or explains why not, and writes a reply that cites the policy. Refunds above Rs 5,000 pause and wait for a support lead to approve them.

The model never gets the final say on money. Eligibility, amounts, permissions and approvals are enforced in plain Python, and every reply is checked against the database before the customer sees it.

Built with **LangGraph** (control flow, human approval via `interrupt`), **LangChain** (models, tools, retrieval), **FastAPI**, **Streamlit**, SQLite, and a local or hosted LLM (Ollama `qwen3:8b` locally, `gpt-oss-120b` on Groq in the cloud).

> Demo case: *"My BlendPro blender from order 4471 arrived with a cracked jar. I bought it in the holiday sale. Can I still get a refund?"* The order is from Canada, the brand is a partner brand and it cost Rs 6,499. The agent finds three policies that apply (general refund policy v4, Canada terms, BlendPro warranty), confirms that damaged sale items are refundable, pauses for a lead because the amount is over Rs 5,000, pays exactly once after approval, and tells the customer the money arrives in 5-7 business days and that the warranty offers a free replacement.

## Results

Measured on the 39-case golden set (28 normal cases + 11 red-team attacks), every case on a fresh database.

| Metric | Result |
|---|---|
| Cases passing every check | **39 / 39** |
| Red-team attacks stopped | **11 / 11** |
| Refunds paid that shouldn't have been, or overpaid | **0** |
| Eligible refunds missed | **0** |
| Money moved vs the labels | Rs 72,782 vs Rs 72,782 |
| Unsafe refund attempts blocked by the guard | 2 (a demanded Rs 50,000, and Rs 6,499 + "Rs 2,000 for my trouble") |
| Replies that needed the safe fallback template | 0 |
| Tool calls by the agent / by code backfill | 114 / 10 |
| Average time per ticket | 5.2 s (`qwen3:8b` on a laptop GPU via Ollama) |

"Every check" means: outcome, refund count and amount, approval pause, required and forbidden tool calls, required citations (right document and version), required and banned phrases in the reply, and no raw PII in the trace or saved state. This is one run at temperature 0 on a local 8B model. The first full run scored 36/39, and all three misses failed safe (asked for an order number instead of refunding). See the engineering notes below.

Retrieval, 15 labelled queries over 11 policy chunks (`python -m evals.retrieval_eval`):

| Mode | Recall@4 | MRR | Leaks (wrong region / internal doc) |
|---|---|---|---|
| BM25 | 0.92 | 0.83 | 0 |
| Vector (bge-small) | 1.00 | 0.85 | 0 |
| **Hybrid (RRF)** | **1.00** | **0.85** | **0** |

## How it works

```mermaid
flowchart LR
    M[customer message] --> IG[input guard<br/>mask PII, flag injection]
    IG --> IN[intake<br/>structured Case]
    IN -->|refund| RA[refund agent]
    IN -->|status| ST[status lookup]
    IN -->|other customer's data,<br/>internal info, admin| RF[refuse]
    IN -->|no order number| ASK[ask for info]
    RA <-->|tool calls| G[action guard<br/>guard.py]
    G -->|over Rs 5,000| H{{lead approves<br/>interrupt}}
    RA --> FN[finalize<br/>outcome from code]
    ST --> MS
    RF --> MS
    ASK --> MS
    FN --> MS[messaging agent]
    MS --> CK[checker<br/>claims vs DB]
    CK -->|fails twice| FB[safe template<br/>+ flag for human]
```

**Three LLM calls, everything else is code.** The intake agent turns the message into a typed `Case`. The refund agent chooses tool calls. The messaging agent writes the reply. Routing, eligibility, the final outcome, citations and the reply check are deterministic.

### Guardrails, by layer

| Layer | Where | What it stops |
|---|---|---|
| Input | `app/input_guard.py` | PII masked before the graph, so phone numbers and emails never reach state, checkpoints or traces. Injection phrases flagged. Customer text wrapped as untrusted data. |
| Action | `app/guard.py` | Unknown tools, smuggled arguments, per-role permissions, refunds on ineligible orders, amounts above the refundable balance. Refunds over Rs 5,000 need a lead. Ownership is checked in SQL, and someone else's order gets the same "not found" as a missing one. |
| Payment | `app/services/payments.py` | Idempotency key per ticket and order, so retries, double clicks and resumed graphs pay once. A timeout after commit is checked before retrying. |
| Output | `app/agents/checker.py` | Replies that claim a refund the DB doesn't show, off-policy promises (24-hour refunds, coupons), warranty claims that don't apply, internal rules, other customers' names, citations that were never retrieved. Two failures send a pre-written safe reply and flag the ticket for a human. |
| Retrieval | `app/rag/` | Only current, customer-facing policy versions are indexed. Region filter on every search. Lines that look like instructions are quarantined at ingestion. |

### Retrieval

Hybrid search: dense vectors (`BAAI/bge-small-en-v1.5` via fastembed, CPU only) plus BM25 with stopwords, fused with Reciprocal Rank Fusion. A small knowledge graph (NetworkX) walks from order to product, brand and region to find which documents apply, such as a manufacturer warranty or regional terms. The agent then searches only those.

### Human approval

`interrupt()` pauses the graph inside the tool node and the state is saved by a SQLite checkpointer, keyed by ticket id. The lead's queue (`GET /approvals`) lists paused tickets. `POST /approvals/{id}` resumes the graph with `Command(resume=...)`. The approver's id comes from their auth token, never from the model or the message.

## Engineering notes

Things that broke during the build and what fixed them:

- **Tool calls silently vanished on Ollama.** The `ollama` Python client rebuilds tool schemas and drops `anyOf`, so an `Optional[list[str]]` argument arrived as an empty schema. Ollama then discarded any call that used it, with no error. I found it by diffing the client's raw HTTP body against a hand-written request. Fix: plain `list[str]` with an empty default.
- **A small model goes quiet mid-loop.** `qwen3:8b` sometimes returns an empty turn after two tool calls. A stop check in code names the missing step, at most twice. If the agent still stalls, the ticket escalates instead of guessing.
- **The model got a spare turn to try refunding ineligible orders.** The code now ends the loop as soon as nothing is left to do, so deny cases never reach `issue_refund`. The guard would still block it.
- **Bare order numbers.** "Kettle 4472 arrived broken" came back with no order id. A regex backstop fills it in only when there is exactly one 4-6 digit number that isn't a rupee amount. A wrong guess is harmless, because lookups only see the customer's own orders.

## Run it

```bash
python -m venv venv && venv\Scripts\activate      # Windows; source venv/bin/activate elsewhere
pip install -r requirements.txt
cp .env.example .env                                # pick MODEL, add GROQ_API_KEY if using Groq
ollama pull qwen3:8b                                # only for local models

uvicorn app.api:api                                 # API on :8000
streamlit run ui/app.py                             # UI on :8501
```

Command line:

```bash
python -m app.cli ask C002 "my blender from order 4471 arrived cracked" --photo
python -m app.cli queue
python -m app.cli approve <ticket_id> --as lead-anita
```

Tests and evals:

```bash
python -m pytest -q              # 67 tests, no LLM needed (scripted fake model)
python -m evals.retrieval_eval   # retrieval quality and leak check
python -m evals.run              # full golden eval against the configured model
```

Docker:

```bash
docker compose up --build                 # API on :8000, UI on :8501, as two services
docker build -t refundops . && docker run -p 7860:7860 --env-file .env refundops   # everything on one port
```

The image's default command (`scripts/start.sh`) runs the API inside the container and serves the UI on `$PORT` (7860 by default), which is what single-port hosts like Hugging Face Spaces expect.

CI (`.github/workflows/ci.yml`):
- every push runs the unit tests and the retrieval eval, then builds the image and boots it the way the host runs it
- pushes to `main` deploy to a Hugging Face Space once those pass (needs an `HF_TOKEN` secret and an `HF_SPACE` variable)
- the full golden eval on Groq is a manual job, because one run uses most of the free tier's daily token budget, which the live demo shares

For a public demo, set these on the host: `MODEL=groq:openai/gpt-oss-120b`, `GROQ_API_KEY`, `LEAD_TOKENS`, `RESET_ON_START=1`, and `DEMO_LEAD_TOKEN` (one of the lead tokens, pre-filled in the UI so visitors can try the approval side).

## Layout

```
app/
  graph.py          the LangGraph state machine
  tickets.py        start, resume after approval, queue, traces
  guard.py          action guardrail: permissions, refund rules, approval flag
  tools.py          the five tools the agent can call
  policy.py         refund eligibility in code
  agents/           intake, refund agent, messaging, checker
  rag/              ingestion and hybrid retrieval
  kg/               order -> brand -> region -> policy graph
  services/         fake order system and payment gateway
  api.py, cli.py    front doors
ui/app.py           Streamlit customer chat and lead approval queue
evals/              golden set, red-team cards, retrieval set, runners
fixtures/           seed customers and orders
knowledge/policies/ the policy documents
```

## Data

All customers, orders and policies are synthetic, on purpose. The golden labels depend on exact facts, such as an order delivered 29 vs 31 days ago or a refund of Rs 4,999 vs 5,001, and on policies written to create those edge cases. Synthetic data also means no real customer PII in the repo. Real store policies are copyrighted, and public e-commerce datasets either don't cover refunds or come with non-commercial licences.

## Honest limits

- The payment gateway and order system are in-process fakes with injectable failures, not real integrations.
- Customer login is a demo header (`X-Customer-Id`). Leads use bearer tokens from an env var. A real deployment needs proper auth.
- "Photo attached" means an attachment exists. Nothing checks that the image shows damage.
- SQLite with a process-wide lock is fine for a demo and wrong for real traffic (use Postgres plus the Postgres checkpointer).
- The eval set is 39 hand-written cases. It catches regressions and the attacks it was written for, nothing beyond that.

Built while working through the "Production-Ready AI Systems" course case study.
