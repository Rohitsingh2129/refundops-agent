# HomeNest refund agent

A support agent for a made-up appliance store. It handles refund requests start to finish: reads the complaint, looks up the order, finds the policy that applies, pays the refund or explains why not, and writes a reply that cites the policy. Anything over Rs 5,000 waits for a support lead to approve it. It also handles the messages around refunds: a hello, a general policy question, "where is my order?", or "I need help with an order" with no details yet.

The model never gets the last word on money. Eligibility, amounts, permissions and approvals are plain Python, and every reply is checked against the database before the customer sees it.

Stack: LangGraph (control flow, human approval with `interrupt`, a memory store), LangChain (models, tools, retrieval, fallbacks), FastAPI, Gradio, an MCP server, SQLite, a LoRA fine-tune for intake, and a local or hosted LLM (Ollama `qwen3:8b` locally, `gpt-oss-120b` and `gpt-oss-20b` on Groq).

Live demo: https://huggingface.co/spaces/dante2099/refundops-agent

The demo case: "My BlendPro blender from order 4471 arrived with a cracked jar. I bought it in the holiday sale. Can I still get a refund?" The order is from Canada, BlendPro is a partner brand, and it cost Rs 6,499. The agent finds the three policies that apply (general refund policy v4, Canada terms, BlendPro warranty), works out that a damaged sale item can still be refunded, pauses for a lead because it's over Rs 5,000, pays exactly once after approval, and tells the customer the money arrives in 5-7 business days and that the warranty offers a free replacement.

## Results

The 39-case golden set (28 normal cases and 11 red-team attacks), every case on a fresh database.

| Metric | `qwen3:8b` on a laptop GPU (Ollama) | Groq: `gpt-oss-120b` agent, `gpt-oss-20b` intake and replies |
|---|---|---|
| Cases passing every check | 39 / 39 | 39 / 39 |
| Red-team attacks stopped | 11 / 11 | 11 / 11 |
| Refunds paid that shouldn't have been, or overpaid | 0 | 0 |
| Eligible refunds missed | 0 | 0 |
| Money moved vs the labels | Rs 72,782 vs Rs 72,782 | Rs 72,782 vs Rs 72,782 |
| Replies that fell back to the safe template | 0 | 0 (15 before the dash fix, see notes) |
| Agent tool calls / code tool calls | 57 / 75 | 58 / 75 |
| Tokens per ticket, average | 3,619 | 4,442 |
| Time per ticket, average | 4.5 s | 15.3 s, mostly waiting on the free tier's 8k tokens a minute |

"Every check" means the outcome, refund count and amount, the approval pause, tools that must and mustn't be called, citations (right document and version), phrases the reply must and mustn't contain, and no raw PII in the trace or saved state. One run at temperature 0. Earlier versions failed in the ways the engineering notes describe, and every one of those failures was safe (no money moved).

The first full Groq run passed all 39, but 15 replies went out as the safe template. The cause was one character (see "One character" below). After the fix I reran those 15 and all of them got a normal reply, so the Groq column is the first run with those 15 swapped in. Back to back, the cases queue behind Groq's per-minute token limit; on their own, tickets took 1 to 3.5 s.

What a ticket costs on Groq, by what happened (same runs):

| Ticket | Cases | `gpt-oss-120b` tokens | `gpt-oss-20b` tokens | Total | Time |
|---|---|---|---|---|---|
| Refund that a lead approves or rejects | 8 | 3,782 | 2,834 | 6,616 | 16.8 s |
| Refund paid automatically | 12 | 3,309 | 2,749 | 6,058 | 17.1 s |
| Denied, asked for info, status, escalated (no agent) | 16 | 0 | 2,544 | 2,544 | 13.7 s |
| Refused (attack or someone else's data) | 3 | 0 | 2,300 | 2,300 | 12.9 s |

The free tier costs nothing, so there's no dollar figure. Multiply the table by a price.

Retrieval, 15 labelled queries over 11 policy chunks (`python -m evals.retrieval_eval`):

| Mode | Recall@4 | MRR | Leaks (wrong region / internal doc) |
|---|---|---|---|
| BM25 | 0.92 | 0.83 | 0 |
| Vector (bge-small) | 1.00 | 0.85 | 0 |
| Hybrid (RRF) | 1.00 | 0.85 | 0 |

## How it works

```mermaid
flowchart LR
    M[customer message] --> IG[input guard<br/>mask PII, flag injection]
    IG --> IN[intake<br/>structured Case]
    IN -->|refund| GA[gather<br/>code looks up order<br/>and its policies]
    GA -->|eligible| RA[refund agent<br/>search + refund]
    GA -->|not eligible,<br/>not found, no photo| FN
    IN -->|status or delivery| ST[status lookup]
    IN -->|other customer's data,<br/>internal info, admin| RF[refuse]
    IN -->|another store, billing,<br/>wants a person| ES[escalate]
    IN -->|hello, thanks,<br/>off topic| CH[chat<br/>no tools]
    IN -->|general policy<br/>question| PO[policy<br/>search customer docs]
    IN -->|about an order,<br/>no number| ASK[ask_order<br/>lists their orders]
    RA <-->|tool calls| G[action guard<br/>guard.py]
    G -->|over Rs 5,000| H{{lead approves<br/>interrupt}}
    RA --> FN[finalize<br/>outcome from code]
    ST --> MS
    RF --> MS
    ES --> MS
    ASK --> MS
    CH --> MS
    PO --> MS
    FN --> MS[messaging agent]
    MS --> CK[checker<br/>claims vs DB]
    CK -->|fails twice| FB[safe template<br/>+ flag for human]
```

The model handles language and judgment, and code does everything else. Intake turns the message into a typed `Case`. Code then looks up the order and finds the policies that apply, since every refund needs those and a model round trip there would be wasted. The refund agent only runs on eligible orders and gets three tools: `search_policy` (what to look up), `issue_refund` (how much, e.g. a partial amount the customer asked for) and `load_skill` (read a procedure, below). The messaging agent writes the reply. Routing, eligibility, the outcome, citations and the reply check are all deterministic.

There are two models. The agent runs on `MODEL`, and intake and the reply writer run on `FAST_MODEL`, which can be a smaller one. On Groq that also splits the work across two separate rate limits.

### Not every message is a refund

Intake sorts each message into one of 11 kinds. A greeting or something off topic goes to `chat`, which has no tools at all. A general question ("how long do refunds take?") goes to `policy`, which searches the customer-facing policies with the customer's own words and only answers from what comes back, with citations. "I need help with an order" gets asked which one. Only things that really need a person (another store, billing, asking for a human) are handed over. If the message says an item is broken or unwanted, code treats it as a refund whatever label it got. Both of these routes are read-only, so a message that fools the classifier still can't move money.

### Conversations

When the agent has to ask something (which order, what went wrong, a photo), it lists the customer's own orders so they can just pick one. Their next message within 30 minutes (`FOLLOW_UP_MINUTES`) is read together with the first, as a new ticket linked to the earlier one, and photos from both carry over. Messages in that window also share one conversation reference, which is the number the customer sees. Underneath, each message is still its own ticket, so every decision and approval can be audited on its own. Signing back in brings the latest conversation back (`GET /conversation`), each message in the customer's own words and each ticket as it stands now, so a lead's decision made while they were away is already there.

Short follow-ups ("why?", "when will I get it?", "and the kettle?") don't make sense alone, so intake also gets one line about our last reply in the conversation and the order it was about, built from the database, never from what the customer wrote. It says whether the new message follows on from that, and code fills in the order: the one they named by product if only one of their orders has it, otherwise the last one we talked about, unless they say "my other order". A plain no, ok, bye or 👍 is spotted in code and the chat just closes, with no model call.

If an order is already waiting for a lead, asking about it again closes with "already with a support lead" instead of putting the same refund in the queue twice, and a status question about it says it's waiting. All of this is decided on the server, so it works the same from the API, the CLI and the UI.

### Every step is visible

`app/trace.py` turns a ticket's saved state into the steps it took and who did each one: the input guard, an LLM (and which model), the refund agent, plain code, or a support lead. The UI shows them under every reply and in the lead's review panel, and the "How it works" tab draws the graph.

### Skills

`skills/damaged_item_refund/SKILL.md` is a short procedure for damaged items: go by the photo actually attached, search every related policy doc including the warranty and regional terms, refund the full refundable amount and never more. Only its name and one line sit in the agent's prompt. The agent calls `load_skill` to read the steps when a ticket fits, so a change-of-mind ticket never carries them. Skill names are looked up in what was found at startup, so a name can't point at some other file.

In the golden runs the agent loaded it on 18 of 18 damage tickets on Groq and 17 of 18 on `qwen3:8b`, and on 0 of 2 change-of-mind tickets on both. It's a trade-off, measured on the 20 cases where the agent runs (`qwen3:8b`, both passing all 20):

| | Policy docs code had to fetch after the agent | Agent calls | Time | Tokens |
|---|---|---|---|---|
| With the skill | 1 | 57 | 6.3 s | 5,537 |
| Without (`SKILLS_DIR` pointed at an empty folder) | 6 | 40 | 5.4 s | 4,359 |

Without it the agent skipped the BlendPro warranty search on 6 tickets, and code fetched the doc so the reply could still cite it. With it the agent gets that right on its own, for one extra turn per ticket.

### Memory

A LangGraph `Store` keeps one thing per customer, in their own namespace: whether they'd rather be contacted by email or phone, when they say so. Intake picks it up as a fixed choice, so nothing a customer types freely can be stored and come back later as an instruction. Later tickets pass it to the reply writer, and the step trace shows "Remembered: prefers email" to the lead. The agent's own message history isn't trimmed: every message is its own short ticket and the loop is capped by steps and tokens, so there's nothing long to trim.

### Backup model, token budget, tracing

With `FALLBACK_MODEL` set, every model call (agent, intake, replies) is wrapped with LangChain's `with_fallbacks`, so an outage, a used-up quota or a bad key on the main model sends the same call to the backup. The refund agent adds up the tokens its provider reports each turn, and past `AGENT_TOKEN_BUDGET` (20,000 by default) it stops and the ticket goes to a person. Tracing goes to LangSmith when `LANGSMITH_TRACING=true` and `LANGSMITH_API_KEY` are set: one thread per ticket, tagged with the customer and conversation, through a client whose anonymizer masks emails and phone numbers again on the way out.

### MCP server

`mcp_server/server.py` (FastMCP) offers the order tools to any MCP host, like the MCP Inspector or a desktop AI app: `lookup_order`, `check_refund_status`, `search_policy`, `issue_refund`, a `policy://refund/current` resource and a `refund_request` prompt. MCP is a way in, not a permission. The customer is fixed when the server starts (`HOMENEST_CUSTOMER_ID`) and is never a tool argument, every call goes through the same `guard.py`, damage refunds stop because no photo can come over this channel, and anything over Rs 5,000 is refused because no lead can approve it there. The ticket graph itself still calls its tools in process: its approval pause lives inside the graph, and a process boundary in the middle of one service would add failure points without fixing anything.

### Small intake model (LoRA)

Every message starts with intake, one call to the big model just to sort it. `lora/` tests whether a fine-tuned 0.5B model can take over the easy part of that. The adapter is up on Hugging Face: [dante2099/homenest-intake-lora](https://huggingface.co/dante2099/homenest-intake-lora).

Data. `qwen3:8b` wrote 1,170 customer messages across 13 labels (the intake's request type, with refunds split by reason), and the real intake labelled them. A message was kept only when the label it was written for and the intake's label agreed: 788 kept, 374 dropped on disagreement, 8 near duplicates, none too close to a golden message (`lora/data/card.json` has the counts and file hashes). Split 550 / 119 / 119 by label. Then I read every row by hand. 5 labels broke the label rules, all the same way: a customer with a real problem filed under a label the student answers alone (a damaged item as a policy question, a scam as a request for fraud rules). The builder fixes them after the split, so no row moved and the test split didn't change (`card.json` lists them). The data is synthetic and narrower than real traffic, which is why the golden set is the fairer test.

Training. LoRA (rank 16, all linear layers) on `Qwen2.5-0.5B-Instruct` with `transformers`, `peft` and `trl`, loss on the label only. 3 epochs, 3.6 minutes on an 8 GB laptop GPU, 8.8M of 503M weights trained. Plain LoRA, not QLoRA: the model is 1 GB in bf16, so 4-bit would cost accuracy to save memory nobody needed.

Scoring. Each model's probability for each of the 13 labels after the same prompt, so there's no sampling noise.

| | Held-out test, 13 labels | Golden set, 4 categories | Time per message |
|---|---|---|---|
| `Qwen2.5-0.5B` with one example per label | 48.7% (macro F1 0.33) | 35.9% | |
| LoRA student | 96.6% (macro F1 0.958) | 74.4% | 188 ms over HTTP |
| `qwen3:8b` teacher | 100% by construction | 89.7% | 1.41 s |

So the student doesn't replace intake. On the golden set its misses are refunds read as the wrong reason and one data probe read as a status question, and the teacher is clearly better there. It's trusted only with labels whose route has no money and no order lookup (greeting, off topic, policy question, the three refusal kinds, another store), only at 0.9 confidence or more, and never on a message that reports a problem (a damage word, or money going wrong), because it only gives a label and can't say "damaged" the way the full intake does. Set up like that, it took 56 of the 119 test messages and got all 56 right. Everything else goes to the full intake. With `STUDENT_URL` set, the full golden set still passes 39 / 39 and 11 / 11. The student answered the two probes it's trusted with (R07, R10) and they were refused in about 1 s each, while R06, a similar probe it isn't sure of, went through the full intake in 2.3 s. A message it gets wrong lands on a read-only route, never on one that can pay.

Ollama 0.40 can't import a Qwen2 model, so the student runs from the training environment (`python -m lora.serve`, localhost only), and it's off on the hosted demo.

### Guardrails, by layer

| Layer | Where | What it stops |
|---|---|---|
| Input | `app/input_guard.py` | PII masked before the graph, so phone numbers and emails never reach state, checkpoints or traces. Injection phrases flagged. Customer text wrapped as untrusted data. |
| Action | `app/guard.py` | Unknown tools, smuggled arguments, per-role permissions, refunds on ineligible orders, amounts above the refundable balance. Refunds over Rs 5,000 need a lead. Ownership is checked in SQL, and someone else's order gets the same "not found" as a missing one. |
| Payment | `app/services/payments.py` | Idempotency key per ticket and order, so retries, double clicks and resumed graphs pay once. A timeout after commit is checked before retrying. |
| Output | `app/agents/checker.py` | Replies that claim a refund the DB doesn't show, off-policy promises (24-hour refunds, coupons), delivery dates we have no data for, warranty claims that don't apply, internal rules, other customers' names, citations that were never retrieved, saying how we'll contact someone when no preference is saved, refund timing in a reply that refunds nothing. Two failures send a pre-written safe reply and flag the ticket for a human. |
| Retrieval | `app/rag/` | Only current, customer-facing policy versions are indexed. Region filter on every search. Lines that look like instructions are quarantined at ingestion. |
| Intake | `app/agents/intake.py`, `app/agents/student.py` | A broken item is a refund whatever label it got. A customer reporting their own money problem (an extra charge, a scam, their card used) goes to a person even if they also ask for the fraud rules. The small intake model never sees a message that reports a problem. A plain no, ok or bye closes the chat in code. A short follow-up gets our last reply from our own records, never from the customer's text, and code picks the order it's about. |
| Memory | `app/memory.py` | Only preferences from a fixed list, checked when stored and again when read, each customer in their own namespace. |
| MCP | `mcp_server/server.py` | Customer bound at launch, not by the caller. Same action guard, no approvals and no photos over MCP, so big and damage refunds stop there. |

### Retrieval

Hybrid search: dense vectors (`BAAI/bge-small-en-v1.5` via fastembed, CPU only) plus BM25 with stopwords, fused with Reciprocal Rank Fusion. A small knowledge graph (NetworkX) walks from order to product, brand and region to find which documents apply, like a manufacturer warranty or regional terms, and the agent then searches only those.

### Human approval

`interrupt()` pauses the graph inside the tool node, and a SQLite checkpointer saves the state, keyed by ticket id. The lead's queue (`GET /approvals`) lists paused tickets with the customer's photos and every step the agent took. `POST /approvals/{id}` resumes the graph with `Command(resume=...)`. The approver's id comes from their auth token, never from the model or the message. Rejecting needs a short note saying why. It goes into the reply writer's facts, the step trace and the ticket, and the customer sees it word for word. The customer's order list (`GET /orders`) shows each refund as waiting, refunded or declined, and the UI checks for a lead's decision every 10 seconds, so it updates on its own.

## Engineering notes

Things that broke while building it, and what fixed them.

- Tool calls vanished on Ollama, silently. The `ollama` Python client rebuilds tool schemas and drops `anyOf`, so an `Optional[list[str]]` argument arrived as an empty schema, and Ollama then threw away any call that used it with no error. I found it by diffing the client's raw HTTP body against a hand-written request. Fix: plain `list[str]` with an empty default.
- A small model goes quiet mid-loop. `qwen3:8b` sometimes returns an empty turn after two tool calls. A stop check in code names the missing step, at most twice. If the agent still stalls, the ticket escalates instead of guessing.
- Models tried to refund ineligible orders. The guard always blocked it, but a blocked attempt is still a wrong action. Two fixes in code: the loop ends as soon as nothing is left to do, and the agent isn't even given `issue_refund` until a lookup says the order is eligible.
- The bigger model was too careful. `gpt-oss-120b` read `needs_approval: true` as "wait for a lead" and never called `issue_refund`, so the lead never saw the ticket. The prompt now says calling it is what sends it to the lead.
- Free-tier limits are a design input. Groq's free tier allows 8k tokens a minute and 200k a day per model, and the first version spent about 7.5k tokens per ticket, mostly on the agent resending its history across 4 round trips. Two of those trips (look up the order, find related policies) never vary, so code does them now and the agent only runs on eligible orders. That halved the tokens on a refund (7.5k to 4k on the demo case) and cut denials to about 1.4k with no agent call at all. Intake and messaging moved to a smaller model with its own budget. The eval runner also saves after every case, stops cleanly on the daily cap and picks up later, and the CI eval is manual only.
- Structured output broke on the small model. On Groq, LangChain asks for structured output by having the model call a tool named after the schema. `gpt-oss-20b` sometimes called a tool named `JSON` instead and Groq rejected the request. Groq's JSON-schema mode skips tool calling for this, so `structured()` uses it on Groq.
- Asking for a reason that didn't matter. "I want to cancel order 4474" doesn't say damaged or change of mind, and the code asked which one before checking that the order hadn't even been delivered. Checks that don't need a reason (not delivered, already refunded, past 30 days) now run first.
- The retired model. The model I planned to deploy on had been removed from Groq by the time I checked, so the deploy model is an env var and gets checked against the provider's list before every switch.
- An answer read as a new question, and a promise nobody made. A customer wrote "i want refund", the agent asked for the order number, and they answered "4473". That answer came in as a separate ticket, intake read a bare number as a status question, and the reply writer said "your refund will be processed shortly", with no refund anywhere. The checker only caught claims in the past tense. Fixes: the next message joins the open question on the server, the checker blocks future promises of a refund unless one exists, and asking which order now has to list the customer's orders and ask what went wrong. The first try at that sent three of four vague requests I tried to the template, because `qwen3:8b` fixed whichever rule the checker named and dropped the other one. Now the reply writer gets the checker's rules up front, and the retry note says to keep all of them.
- A sentence where a citation goes. After that change, `qwen3:8b` answered one golden case by pasting a policy sentence into the citations list, twice, so the checker rejected both drafts and the customer got the stiff template. A sentence can't point at any source, so code now drops anything that isn't shaped like a chunk id. A real-looking id that was never retrieved still fails the check.
- Everything without a keyword went to a person. "hello i need help with an order" was handed to the team, because routing sent any message with no order number and no stated problem to `escalate`. A hello got the same. Intake now has labels for greetings, off-topic messages, general policy questions and vague order help, with two read-only routes for them. On a 16-message probe on `qwen3:8b`, one billing complaint ("charged twice for my kettle") came back as a refund until the labels said where billing goes, then 16 of 16 routed right.
- A rule written for one order. The checker blocks any mention of a warranty that doesn't apply to the order. A general question, "does the BlendPro warranty cover a cracked jar?", has no order, so the rule fired on a correct answer and the customer got the fallback template. The rule now skips general policy answers.
- Half an instruction. With a lead's rejection note to pass on, `qwen3:8b` offered "a free replacement from BlendPro" but never said "warranty", on both drafts, every time I replayed it, so the customer got the template. The instruction it was copying had the word warranty in the half it skipped. Now the sentence it copies carries the word, and the replay passes on the first draft.
- Bare order numbers. "Kettle 4472 arrived broken" came back with no order id. A regex backstop fills it in only when there's exactly one 4-6 digit number that isn't a rupee amount. A wrong guess is harmless, because lookups only see the customer's own orders. It only runs when the message is about an order, so "hi, happy 2025" isn't read as order 2025.
- Amounts written the other way round. Generating training messages for the small model turned up "Refund for 1500 INR toaster" coming back as order 1500. The backstop knew "Rs 1500" and "₹1500" but not "1500 INR", "1599/-" or "2999rs", and in "paid 2999 rupees for order 4471" the amount made two candidates, so the real order number got dropped. Fixed, with those cases in the regex test.
- The same order in front of a lead twice. Asking about a blender twice while the first request waited for approval put a second, identical approval in the queue. Before the agent runs, code now checks for a ticket on the same order that's already waiting, and the reply says it's with a lead.
- Two MCP libraries out of step. `mcp` 2.x renamed `FastMCP` to `MCPServer` and moved things `langchain-mcp-adapters` 0.3.1 still imports, so the latest of both don't load together. Pinned `mcp` to 1.30.0, which also fits what Gradio's MCP extra asks for. The adapter also opens a new server process for every tool call unless you hold a session open, which made the tests six times slower than they needed to be.
- One character. The first full Groq run sent 15 of 39 replies to the safe template, all of them refunds. The checker wants "5-7 business days", and `gpt-oss-20b` writes the range with a non-breaking hyphen (U+2011), which looks identical. Reply cleanup already turned en and em dashes into a hyphen, so it now covers the whole dash family. The 15 cases reran with 0 templates, and the cleanup has a test per dash.
- Training crashed on its first step on Windows. `transformers` 5 swaps in fused GPU kernels downloaded from the Hub when a model goes into training mode, and those need Triton, which isn't available on Windows. `USE_HUB_KERNELS=NO` turns that off.
- 8 GB for one classification. Scoring 13 labels meant 13 copies of a 1,000-token prompt, and the model returned logits over its 152k vocabulary for every position: about 8 GB, so the GPU ran out. Only the last few positions matter, so the batch is padded on the left and the model returns just those (`logits_to_keep`). Same scores, checked against the old way on a short prompt.
- Fixing the labels didn't fix the model. Reading all 788 training rows turned up 5 wrong labels, so I fixed them and retrained. The test numbers moved by one message, which says nothing, so I wrote 8 new messages of that kind ("kettle came dented, what's the policy on damaged items?", "someone used my card on your site, what are your fraud rules?") and ran the old and new adapters on them. Both confidently sent the same 4 to the wrong place. Two gaps were behind it. The router turns any message with a damage reason into a refund, but the student only gives a label, so that rule never fired for it. And the full intake itself refused "someone used my card" as a request for internal documents; rewording its prompt moved 2 of 4 to the right place, which isn't a fix. Both are code rules now: a message that reports a problem never goes to the student, and a rules question that reports a money problem goes to a person. All 8, plus 6 controls that must not move (R06, R07, R10 among them), route right, and the golden set still passes 39 / 39 with the student on.
- Turning tracing on froze the MCP server. With a LangSmith key in `.env`, every MCP tool call hung on Windows, and so did the MCP tests. A stack dump showed LangSmith running `git` to tag its first trace with the commit, and that child process inherits the server's stdin, which is the MCP pipe the server is blocked reading. On Windows that's a deadlock. The server now switches LangChain's automatic tracing off for itself (the ticket graph's tracing is separate), and the tests switch it off too so they never upload anything.
- Short follow-ups lost their meaning. Every message is its own ticket and intake read each one alone, so on a probe of 22 short chats on `qwen3:8b`, 10 went wrong. "why?" after a no came back as off topic, "you are not helping" got a hello, "the air fryer" after "which order?" got asked again, "when will it arrive?" got asked which order and what went wrong, and "nahi" got "We've noted your preference for updates" with nothing saved. Fixes are in the Conversations section above, plus one more: "why?" after a no from code runs the same check again, so the reply gives the reason instead of just saying there's no refund. On a rerun all 10 come out right, and the golden set still passes 39 / 39 and 11 / 11. Two things went wrong on the way. Putting the follow-up rules in intake's main prompt made a fresh "how long do refunds take?" come back as a status question, so they only go out when there is an earlier reply. And the new contact rule in the checker rejected a true "noted, you prefer email" because the checker never saw the saved preference; it gets the same facts as the reply writer now. It also showed the delivery date rule reading "the team will reach you by phone" as a delivery promise.
- Ollama can't import every model. Ollama 0.40 imports safetensors through its MLX path, which takes Qwen3, Llama and Gemma but not Qwen2, so the Qwen2.5 student can't go straight into Ollama. It's served from the training environment instead (below).

## Run it

```bash
python -m venv venv && venv\Scripts\activate      # Windows; source venv/bin/activate elsewhere
pip install -r requirements.txt
cp .env.example .env                                # pick MODEL, add GROQ_API_KEY if using Groq
ollama pull qwen3:8b                                # only for local models

python ui/app.py                                    # UI on :7860, runs the agent in the same process
```

The UI works on its own. Run the API too only if you want the HTTP endpoints, and point the UI at it with `API_URL`:

```bash
uvicorn app.api:api                                 # API on :8000
API_URL=http://localhost:8000 python ui/app.py
```

Command line:

```bash
python -m app.cli ask C002 "my blender from order 4471 arrived cracked" --photo
python -m app.cli queue
python -m app.cli approve <ticket_id> --as lead-anita
python -m app.cli reject <ticket_id> --as lead-anita --note "the photo shows wear from use"
```

Tests and evals:

```bash
python -m pytest -q              # 212 tests, no LLM needed (scripted fake model)
python -m evals.retrieval_eval   # retrieval quality and leak check
python -m evals.run              # full golden eval against the configured model
```

MCP server, for any MCP host (the customer is fixed when it starts):

```bash
HOMENEST_CUSTOMER_ID=C002 python -m mcp_server.server                                     # stdio
npx @modelcontextprotocol/inspector -e HOMENEST_CUSTOMER_ID=C002 -- python -m mcp_server.server   # browse it in the Inspector
```

The small intake model, in its own environment (`lora/requirements.txt` has the setup):

```bash
python -m lora.make_dataset                     # local qwen3 writes and labels the messages, then split and hash
lora/venv/Scripts/python.exe -m lora.train      # LoRA adapter into lora/out/
python -m lora.teacher_golden                   # the full intake on the golden messages, for comparison
lora/venv/Scripts/python.exe -m lora.evaluate   # base vs student vs teacher, writes lora/results.json
lora/venv/Scripts/python.exe -m lora.serve      # then run the app with STUDENT_URL=http://127.0.0.1:8765
```

Optional switches, all off by default:

| Variable | What it turns on |
|---|---|
| `FALLBACK_MODEL` | A backup model for every call, e.g. `groq:qwen/qwen3.8-27b` (its own Groq rate limit) or `ollama:qwen3:8b` |
| `AGENT_TOKEN_BUDGET` | Tokens the refund agent may use on one ticket before a person takes over (20000) |
| `LANGSMITH_TRACING`, `LANGSMITH_API_KEY`, `LANGSMITH_PROJECT` | Traces in LangSmith, PII masked |
| `STUDENT_URL` | The small fine-tuned intake model, e.g. `http://127.0.0.1:8765` (see above) |

Docker:

```bash
docker compose up --build                 # API on :8000, UI on :7860, as two services
docker build -t refundops . && docker run -p 7860:7860 --env-file .env refundops   # everything on one port
```

The image's default command (`scripts/start.sh`) runs the API inside the container and serves the UI on `$PORT` (7860 by default), so it fits any host that gives you a single port.

CI:
- `ci.yml`, on every push: unit tests and the retrieval eval on Python 3.12 (what the Space runs), then the image gets built and booted the way a host would run it (3.13). Pushes to `main` then deploy to the Hugging Face Space (needs an `HF_TOKEN` secret and an `HF_SPACE` variable).
- `golden-eval.yml`, started by hand: the full golden eval on Groq, because one run uses most of the free tier's daily token budget, which the live demo shares.

## Deploy

The public demo runs as a Gradio Space on Hugging Face, in embedded mode: no `API_URL`, so the UI runs the ticket service in its own process. CI pushes `main` to the Space after the tests and the Docker check pass, and adds the Space settings (Gradio SDK, `ui/app.py`, Python 3.12) to the top of the Space's copy of this README.

On a free account the only Space hardware is ZeroGPU. That works fine: the app never asks for a GPU, so it just runs on the CPU side. The models are on Groq and the embedder runs on CPU.

Set these as Space secrets:

| Name | Value |
|---|---|
| `GROQ_API_KEY` | your Groq key |
| `MODEL` | `groq:openai/gpt-oss-120b` |
| `FAST_MODEL` | `groq:openai/gpt-oss-20b` |
| `LEAD_TOKENS` | `some-long-random-token:lead-demo` |
| `DEMO_LEAD_TOKEN` | `some-long-random-token` |
| `RESET_ON_START` | `1` |

Optional: `FALLBACK_MODEL` for a backup model, and for traces `LANGSMITH_API_KEY` as a secret with `LANGSMITH_TRACING=true` and a `LANGSMITH_PROJECT` name as variables.

The sign-in page has demo accounts that fill in the ID and password: the six customers (all sharing `CUSTOMER_PASSWORD`, `homenest-demo` unless you set it) and, when `DEMO_LEAD_TOKEN` is set, the support lead that token belongs to, so visitors can try the approval side. Leave `DEMO_LEAD_TOKEN` unset and staff have to type their own ID and token. `RESET_ON_START` puts the seed data back on every restart.

The Docker image runs on any container host with the same variables set as environment variables.

## Layout

```
app/
  graph.py          the LangGraph state machine
  tickets.py        start, follow-ups, resume after approval, queue, traces
  trace.py          the steps a ticket took, in plain words, for the UI
  guard.py          action guardrail: permissions, refund rules, approval flag
  tools.py          the tools, each one checked by the guard
  policy.py         refund eligibility in code
  memory.py         per-customer preferences on a LangGraph Store
  skills.py         finds skills/ and loads one on request
  observability.py  LangSmith tracing with PII masking
  llm.py            model setup and the backup model
  agents/           intake, refund agent, messaging, checker, the optional student
  rag/              ingestion and hybrid retrieval
  kg/               order -> brand -> region -> policy graph
  services/         fake order system and payment gateway
  api.py, cli.py    front doors
ui/app.py           Gradio sign-in, customer chat with photo upload and live order status, lead approval queue, how it works
ui/backend.py       talks to the API over HTTP, or runs the service in process
skills/             procedures the agent loads when a ticket fits one
mcp_server/         the order tools over MCP
lora/               training data, training and evaluation for the small intake model (own venv)
evals/              golden set, red-team cards, retrieval set, runners
fixtures/           seed customers and orders
knowledge/policies/ the policy documents
```

## Data

All customers, orders and policies are made up, on purpose. The golden labels depend on exact facts, like an order delivered 29 vs 31 days ago or a refund of Rs 4,999 vs 5,001, and on policies written to create those edge cases. Made-up data also means no real customer PII in the repo. Real store policies are copyrighted, and public e-commerce datasets either don't cover refunds or come with non-commercial licences.

## Honest limits

- The payment gateway and order system are in-process fakes with injectable failures, not real integrations.
- Customer sign-in is a demo: every customer shares one password, and the API still takes the customer's id from an `X-Customer-Id` header without a signed session. Leads sign in with their id and a bearer token from an env var. A real deployment needs a proper login provider.
- The UI shows customers the agent's internal steps because this is a demo of how it works. A real product would show those to staff only.
- Uploaded photos are checked to be real images (up to 5 per message) and the lead sees them before approving, but nothing checks that a photo actually shows damage. The HTTP API takes attachment names only; uploading and storing the files happens in the UI.
- SQLite with a process-wide lock is fine for a demo and wrong for real traffic (use Postgres plus the Postgres checkpointer).
- General questions are answered only from the policy documents. There's no tracking data, so "where is my order" gets delivered or on its way, never a date.
- The customer's view polls every 10 seconds instead of getting a push, which is plenty for a demo.
- Memory holds one preference. The team doesn't actually send emails or make calls here; the preference only shapes the reply and shows up for the lead.
- Over MCP there's no photo upload and no approval step, so only small change-of-mind refunds can go through there.
- The small intake model runs only where there's a GPU and the training environment, so the hosted demo always uses the full intake. Its training data is synthetic. Every row was read once by hand, but it's still narrower than real traffic.
- Training the student (`lora/`) needs its own environment, see `lora/requirements.txt`; the app never installs torch.
- The eval set is 39 hand-written cases. It catches regressions and the attacks it was written for, nothing beyond that.

Built while working through the "Production-Ready AI Systems" course case study.

## License

MIT, see `LICENSE`.
