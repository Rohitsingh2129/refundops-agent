"""The production layer: a backup model when the main one fails, a token budget for the agent, tracing setup.

The "dead key" test is the 4.2 check: the main model errors on every call and the ticket still finishes.
"""
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda
from langchain_core.tracers.langchain import LangChainTracer
from langgraph.checkpoint.memory import InMemorySaver

from app import config, llm, observability
from app import graph as graph_mod
from app.agents.intake import Case
from app.agents.messaging import Reply
from app.graph import Deps, build_graph
from app.kg.build import build_graph as build_kg
from app.rag.retrieve import get_retriever
from app.services.payments import PaymentGateway
from app.tickets import start_ticket
from tests.fakes import ScriptedModel, call, damaged, full_run
from tests.test_conversation import state


class DeadKey:
    """Main model with a bad API key: every call blows up."""
    _llm_type = "dead"

    def bind_tools(self, tools):
        return RunnableLambda(self._fail)

    def with_structured_output(self, schema, **kwargs):
        return RunnableLambda(self._fail)

    def _fail(self, messages):
        raise RuntimeError("401 invalid api key")


class Backup:
    """The fallback model, playing a scripted agent or a fixed structured answer."""
    _llm_type = "backup"

    def __init__(self, replies=(), answer=None):
        self.agent, self.answer = ScriptedModel(list(replies)), answer

    def bind_tools(self, tools):
        return RunnableLambda(lambda messages: self.agent.invoke(messages))

    def with_structured_output(self, schema, **kwargs):
        return RunnableLambda(lambda messages: self.answer)


def _graph(conn, monkeypatch, case: Case, model):
    monkeypatch.setattr(graph_mod, "run_intake", lambda message: case)
    monkeypatch.setattr(graph_mod, "run_messaging",
                        lambda outcome, facts, chunks, message, feedback=None: Reply(message="Done.", citations=[]))
    deps = Deps(conn=conn, gateway=PaymentGateway(conn), retriever=get_retriever(), kg=build_kg(conn), model=model)
    return build_graph(deps, InMemorySaver())


def test_a_dead_main_key_still_finishes_the_ticket_on_the_backup(conn, monkeypatch):
    backup = Backup(full_run(4472, 1499))
    monkeypatch.setattr(config, "FALLBACK_MODEL", "backup")
    monkeypatch.setattr(llm, "get_model", lambda name=None: backup)
    g = _graph(conn, monkeypatch, damaged(4472), DeadKey())
    view = start_ticket(g, conn, "C001", "kettle 4472 lid snapped", ["p.jpg"], ticket_id="T1", trace_dir=None)
    assert view["outcome"] == "auto_refund" and backup.agent.calls == 2
    # the backup goes through the same guard, so the refund is still checked and logged
    assert [e["tool"] for e in state(g, "T1")["tool_log"] if e["by"] == "agent"] == ["search_policy", "issue_refund"]


def test_structured_calls_fall_back_too(monkeypatch):
    answer = Case(request_type="greeting", reason="unknown", order_id=None, requested_amount_inr=None,
                  says_photo_attached=False)
    monkeypatch.setattr(config, "FALLBACK_MODEL", "backup")
    monkeypatch.setattr(llm, "get_model", lambda name=None: Backup(answer=answer))
    assert llm.structured(Case, [], "classify", DeadKey()) == answer


def test_without_a_backup_the_error_is_not_hidden(conn, monkeypatch):
    monkeypatch.setattr(config, "FALLBACK_MODEL", "")
    g = _graph(conn, monkeypatch, damaged(4472), DeadKey())
    try:
        start_ticket(g, conn, "C001", "kettle 4472 lid snapped", ["p.jpg"], ticket_id="T1", trace_dir=None)
    except RuntimeError as e:
        assert "401" in str(e)
    else:
        raise AssertionError("expected the dead key to fail the ticket")


def test_an_agent_over_its_token_budget_hands_the_ticket_to_a_person(conn, monkeypatch):
    monkeypatch.setattr(config, "AGENT_TOKEN_BUDGET", 20000)
    huge = call("search_policy", 1, query="damaged item refund")
    huge.usage_metadata = {"input_tokens": 24000, "output_tokens": 1000, "total_tokens": 25000}
    g = _graph(conn, monkeypatch, damaged(4472), ScriptedModel([huge, *full_run(4472, 1499)[1:]]))
    view = start_ticket(g, conn, "C001", "kettle 4472 lid snapped", ["p.jpg"], ticket_id="T1", trace_dir=None)
    s = state(g, "T1")
    # stopped before its search ran, so no money moved and a person picks it up
    assert view["outcome"] == "escalate" and s["over_budget"] and s["agent_tokens"] == 25000
    assert not [e for e in s["tool_log"] if e["by"] == "agent"]
    assert any(step["what"] == "Stopped the agent" for step in view["steps"])


def test_under_budget_nothing_changes(conn, monkeypatch):
    small = call("search_policy", 1, query="damaged item refund")
    small.usage_metadata = {"input_tokens": 900, "output_tokens": 100, "total_tokens": 1000}
    g = _graph(conn, monkeypatch, damaged(4472), ScriptedModel([small, *full_run(4472, 1499)[1:]]))
    view = start_ticket(g, conn, "C001", "kettle 4472 lid snapped", ["p.jpg"], ticket_id="T1", trace_dir=None)
    assert view["outcome"] == "auto_refund" and not state(g, "T1")["over_budget"]


def test_tracing_is_off_without_a_key_and_masks_pii_when_on(monkeypatch):
    monkeypatch.delenv("LANGSMITH_API_KEY", raising=False)
    monkeypatch.setenv("LANGSMITH_TRACING", "true")
    cfg = observability.run_config("T1", "C002", "T0")
    assert "callbacks" not in cfg and cfg["metadata"]["customer_id"] == "C002"

    monkeypatch.setenv("LANGSMITH_API_KEY", "not-a-real-key")
    observability._tracer.cache_clear()
    tracer = observability.run_config("T1", "C002", "T0")["callbacks"][0]
    assert isinstance(tracer, LangChainTracer)
    masked = tracer.client._anonymizer({"text": "call me on 98765 43210 or a.b@mail.com"})
    assert masked == {"text": "call me on [PHONE] or [EMAIL]"}
    observability._tracer.cache_clear()


def test_tokens_from_the_provider_are_counted():
    ai = AIMessage(content="", usage_metadata={"input_tokens": 5, "output_tokens": 2, "total_tokens": 7})
    assert graph_mod._tokens(ai) == 7 and graph_mod._tokens(AIMessage(content="")) == 0
