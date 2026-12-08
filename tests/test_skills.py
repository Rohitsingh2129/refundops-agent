"""Skills: only the name and description sit in the agent's prompt, the steps come in when it asks."""
from langchain_core.messages import AIMessage, ToolMessage

from app import guard, skills
from app.agents.refund import SYSTEM
from app.tickets import start_ticket
from app.tools import Runtime, Session
from tests.fakes import damaged, full_run
from tests.test_conversation import run, state  # noqa: F401  (run is a fixture)


def _rt(conn, role="refund_agent") -> Runtime:
    session = Session(ticket_id="T1", customer_id="C001", region="IN", reason="damaged", has_photo=True, role=role)
    return Runtime(session=session, conn=conn, gateway=None, retriever=None, kg=None)


def test_the_prompt_lists_the_skill_but_not_its_steps():
    body = skills.load("damaged_item_refund")
    assert "damaged_item_refund:" in SYSTEM and "Load it whenever the reason is damaged" in SYSTEM
    assert body and "Search once, with doc_ids" in body and "Search once, with doc_ids" not in SYSTEM


def test_a_skill_name_cant_point_at_another_file(conn):
    rt = _rt(conn)
    for name in ("../../.env", "damaged_item_refund/../../README", "DAMAGED_ITEM_REFUND"):
        assert guard.validate("load_skill", {"name": name}, rt).allowed
        out = guard.execute("load_skill", {"name": name}, rt)
        assert out["ok"] and out["result"].startswith("No skill called")


def test_only_the_refund_agent_can_load_skills(conn):
    assert not guard.validate("load_skill", {"name": "damaged_item_refund"}, _rt(conn, "status_agent")).allowed


def test_a_damage_ticket_that_loads_the_skill_gets_the_steps(conn, run):
    # call() takes the tool name as its own first argument, so build this one by hand
    load = AIMessage(content="", tool_calls=[{"name": "load_skill", "args": {"name": "damaged_item_refund"}, "id": "c0"}])
    agent = [load, *full_run(4472, 1499)]
    g, _ = run({"lid snapped, order 4472": damaged(4472)}, agent=agent)
    view = start_ticket(g, conn, "C001", "lid snapped, order 4472", ["p.jpg"], ticket_id="T1", trace_dir=None)
    s = state(g, "T1")
    shown = next(m for m in s["messages"] if isinstance(m, ToolMessage) and m.tool_call_id == "c0")
    assert "Search once, with doc_ids" in shown.content
    assert view["outcome"] == "auto_refund"
    assert any(step["what"] == "Loaded the damaged item refund skill" for step in view["steps"])
