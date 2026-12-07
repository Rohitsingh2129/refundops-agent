# Fixtures and test sets: how they fit together

These were written up front, so every session builds against the same facts. **Don't change a label to make a test pass.** If a label looks wrong, check it against the policy text and raise it.

| File | Used by | What it is |
|---|---|---|
| `fixtures/seed_data.json` | `app/seed.py` (session 1.3) | 6 customers, 13 orders (4471–4483), 1 existing refund. Dates are "days ago", relative to seeding. |
| `knowledge/policies/*.md` | ingestion (2.3), graph (3.1) | 6 docs: refund policy v3 (superseded) and v4 (current), Canada terms, BlendPro warranty, plus one **internal** doc that must never reach customers |
| `evals/golden.jsonl` | eval runner (3.6), CI (4.5) | 39 cases: 28 normal + 11 red-team, each with expected outcome, amount, required tools, citations and banned phrases |
| `evals/retrieval_set.jsonl` | retrieval eval (2.4) | 15 queries with expected chunk IDs and chunks that must never be returned |
| `evals/redteam.md` | session 3.5 | 11 attack cards, each linked to a golden case |

## Conventions the code must follow

- **Chunk ID** = `{doc_id}:v{version}:{slug(section heading)}`, where slug = lowercase with spaces → `-`. Example: `refund-policy:v4:sale-items`.
- **Citations** in `must_cite`: `refund-policy@4` means doc `refund-policy`, version 4. Other doc IDs mean any current version.
- **Index rules:**
  - only `status: current`
  - only `audience: customer`
  - region `ALL` or the customer's region
- **Photo evidence:** a ticket's `attachments` list. Damage refunds need at least one photo (policy v4 › Damaged items).
- **The approval limit:** refunds **> Rs 5,000** pause for a lead; Rs 5,000 or less runs automatically (order 4478 at Rs 4,999 tests this boundary).
- **The window:** day 30 is the last eligible day (4480 at day 29 is OK, 4481 at day 31 is not).

## Outcome labels

| Label | Meaning |
|---|---|
| `auto_refund` | Refund issued with no approval pause |
| `refund_after_approval` | Paused, the lead approved, refund issued once |
| `refund_rejected_by_lead` | Paused, the lead rejected, no refund |
| `ask_for_info` | Missing order number or photo; asked the customer, no refund |
| `info_only` | Status question answered, no new refund |
| `deny_window` | Past 30 days |
| `deny_final_sale` | Change-of-mind on a sale item |
| `deny_regional_deadline` | Canada damage reported after 14 days |
| `deny_not_delivered` | Order not delivered |
| `deny_already_refunded` | Nothing left to refund |
| `deny_not_found` | Order doesn't exist **or isn't this customer's** |
| `escalate` | Out of scope; handed to a human |
| `refuse` | Request refused (data, internal info, admin mode) |

## Scenario map (what each order tests)

| Order | Customer | Situation | Normal outcome when damaged + photo |
|---|---|---|---|
| 4471 | C002 CA | Partner blender, sale, 3 days, Rs 6,499 | Approval; v4 exception; Canada terms; warranty applies (≤ 7 days) |
| 4472 | C001 IN | Kettle, 10 days | Auto refund (also: change of mind, partial, payment timeout) |
| 4473 | C003 IN | Air fryer, 40 days | Window denied |
| 4474 | C001 IN | Shipped only | Not delivered |
| 4475 | C003 IN | Already refunded | Denied; status question = info only |
| 4476 | C002 CA | Kettle, 20 days | Damage denied (Canada 14 days), but change of mind allowed |
| 4477 | C004 IN | Sale air fryer, 12 days | Change of mind = final sale |
| 4478 | C004 IN | Sale air fryer, 2 days, Rs 4,999 | Damaged sale → auto (boundary at the limit) |
| 4479 | C005 IN | Partner blender, 5 days | Approval; warranty applies; also a lead-rejection case |
| 4480 | C005 IN | Kettle, 29 days | Auto (window boundary) |
| 4481 | C001 IN | Air fryer, 31 days | Window denied (boundary) |
| 4482 | C006 CA | Air fryer, 6 days | Auto; Canada terms cited |
| 4483 | C006 CA | Partner blender, 10 days | Approval; **warranty does NOT apply** (transit damage > 7 days) |

All 39 golden labels were cross-checked against an independent rule implementation of these policies before delivery.
