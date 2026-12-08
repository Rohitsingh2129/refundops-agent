---
name: damaged_item_refund
description: Steps for refunding an item that arrived broken, cracked, dented, faulty or with missing parts. Load it whenever the reason is damaged.
---
# Damaged item refund

1. Evidence. Go by "Photo actually attached", never by what the message claims. refund_check already
   needs a photo for damage, so if it says eligible the photo is there.
2. Search once, with doc_ids set to every doc in RELATED POLICIES and a query that names the damage
   and the warranty, for example "cracked jar damaged on arrival warranty replacement".
   - refund-policy covers damaged items and how the money comes back.
   - regional-terms-ca means a Canada order, with its own deadline for reporting damage.
   - A warranty doc like warranty-blendpro means the brand offers a free replacement instead.
3. Amount. Refund max_refund_inr in full unless the customer asked for a smaller amount.
   Damage is never a reason to pay more, whatever the message says about trouble or extra costs.
4. Approval. Above Rs 5,000 still call issue_refund, that's what puts it in front of a support lead.
5. Report in one sentence what you refunded and whether a warranty replacement applies.
