"""Small knowledge graph linking orders to the policies that apply to them.

Plain vector search can't know that order 4471 is a BlendPro blender bought from Canada, so it
needs both the BlendPro warranty and the Canada terms. Walking the graph does know that.
"""
import sqlite3
from functools import lru_cache

import networkx as nx

from app.rag.ingest import load_policies


def build_graph(conn: sqlite3.Connection) -> nx.DiGraph:
    g = nx.DiGraph()
    for c in conn.execute("SELECT customer_id, region FROM customers"):
        g.add_edge(f"customer:{c['customer_id']}", f"region:{c['region']}", rel="LIVES_IN")
    for p in conn.execute("SELECT product_id, manufacturer_id FROM products"):
        g.add_edge(f"product:{p['product_id']}", f"manufacturer:{p['manufacturer_id']}", rel="MADE_BY")
    for o in conn.execute("SELECT order_id, customer_id, product_id FROM orders"):
        g.add_edge(f"customer:{o['customer_id']}", f"order:{o['order_id']}", rel="PLACED")
        g.add_edge(f"order:{o['order_id']}", f"product:{o['product_id']}", rel="CONTAINS")

    # docs say "manufacturer: BlendPro" in plain text, so resolve names and aliases to an id
    names = {r["name"].lower(): r["manufacturer_id"] for r in conn.execute("SELECT * FROM manufacturers")}
    names.update({r["alias"].lower(): r["manufacturer_id"] for r in conn.execute("SELECT * FROM manufacturer_aliases")})

    for doc_id, meta in _doc_meta().items():
        node = f"doc:{doc_id}"
        g.add_node(node, **meta)
        if meta["manufacturer"]:
            m_id = names.get(meta["manufacturer"].lower())
            if m_id:
                g.add_edge(node, f"manufacturer:{m_id}", rel="COVERS")
        elif meta["region"] != "ALL":
            g.add_edge(node, f"region:{meta['region']}", rel="APPLIES_TO")
        else:
            g.add_edge(node, "region:ALL", rel="APPLIES_TO")
    return g


@lru_cache(maxsize=1)
def _doc_meta() -> dict[str, dict]:
    docs, _ = load_policies()
    meta = {}
    for d in docs:
        meta[d.metadata["doc_id"]] = {
            "title": d.metadata["title"], "version": d.metadata["version"],
            "region": d.metadata["region"], "manufacturer": d.metadata["manufacturer"],
        }
    return meta


def related_policies(g: nx.DiGraph, order_id: int) -> list[dict]:
    order = f"order:{order_id}"
    if order not in g:
        return []
    customer = next(g.predecessors(order))
    region = next(n for n in g.successors(customer) if n.startswith("region:"))
    product = next(g.successors(order))
    manufacturer = next(g.successors(product))

    found = []
    for doc in (n for n in g.nodes if n.startswith("doc:")):
        targets = set(g.successors(doc))
        if "region:ALL" in targets:
            path = f"{doc} applies to every region"
        elif region in targets:
            path = f"{order} placed by {customer} who lives in {region}, which {doc} applies to"
        elif manufacturer in targets:
            path = f"{order} contains {product}, made by {manufacturer}, covered by {doc}"
        else:
            continue
        found.append({"doc_id": doc.removeprefix("doc:"), "title": g.nodes[doc]["title"], "why": path})
    return found
