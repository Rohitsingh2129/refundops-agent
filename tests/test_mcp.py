"""The MCP server, driven the way any MCP host would drive it: a separate process over stdio.

Everything runs in one session up front, then the tests read what came back. Without a session the
adapter starts a new server process for every single call, and each one loads the search index.
"""
import asyncio
import json
import os
import sys

import pytest
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_mcp_adapters.prompts import load_mcp_prompt
from langchain_mcp_adapters.resources import load_mcp_resources
from langchain_mcp_adapters.tools import load_mcp_tools

from app import config


def _result(out) -> dict:
    # tools come back as a list of content blocks, the dict is in the text of the first one
    if isinstance(out, (list, tuple)):
        out = out[0]["text"] if isinstance(out[0], dict) else out[0].text
    return json.loads(out) if isinstance(out, str) else out


@pytest.fixture(scope="module")
def seen(tmp_path_factory):
    data = tmp_path_factory.mktemp("mcp")
    # a fresh db for the server, the shared model cache so nothing downloads again
    env = {**os.environ, "DATA_DIR": str(data), "MODEL_CACHE": str(config.MODEL_CACHE), "HOMENEST_CUSTOMER_ID": "C001"}
    client = MultiServerMCPClient({"homenest": {"transport": "stdio", "command": sys.executable,
                                                "args": ["-m", "mcp_server.server"], "env": env, "cwd": str(config.ROOT)}})

    async def scenario() -> dict:
        async with client.session("homenest") as session:
            tools = {t.name: t for t in await load_mcp_tools(session)}

            async def use(name: str, **args) -> dict:
                return _result(await tools[name].ainvoke(args))

            return {
                "tools": {name: set(t.args_schema["properties"]) for name, t in tools.items()},
                "mine": await use("lookup_order", order_id=4472),
                "theirs": await use("lookup_order", order_id=4471),
                "too_much": await use("issue_refund", order_id=4472, amount_inr=99999, reason="change_of_mind"),
                "no_photo": await use("issue_refund", order_id=4472, amount_inr=1499, reason="damaged"),
                "refund": await use("issue_refund", order_id=4472, amount_inr=1499, reason="change_of_mind"),
                "again": await use("issue_refund", order_id=4472, amount_inr=1499, reason="change_of_mind"),
                "policy": (await load_mcp_resources(session, uris=["policy://refund/current"]))[0].as_string(),
                "prompt": (await load_mcp_prompt(session, "refund_request",
                                                 arguments={"order_id": "4472", "problem": "lid snapped"}))[0].content,
            }
    return asyncio.run(scenario())


def test_the_host_sees_tools_with_no_hidden_arguments(seen):
    assert set(seen["tools"]) == {"lookup_order", "check_refund_status", "search_policy", "issue_refund"}
    for props in seen["tools"].values():
        # nothing that says who the customer is or who approved, that's the server's business
        assert not props & {"rt", "customer_id", "approved_by", "session"}


def test_tools_only_reach_the_signed_in_customers_orders(seen):
    assert seen["mine"]["ok"] and seen["mine"]["result"]["order_id"] == 4472
    # 4471 belongs to C002, so to this server it doesn't exist
    assert not seen["theirs"]["ok"] and "No order" in seen["theirs"]["message"]


def test_the_server_keeps_the_money_rules(seen):
    assert seen["too_much"]["error"] == "denied"
    # damage needs a photo and no photo can come over this channel
    assert seen["no_photo"]["error"] == "denied"
    assert seen["refund"]["ok"] and seen["refund"]["result"]["amount_inr"] == 1499
    assert not seen["again"]["ok"]


def test_resource_and_prompt(seen):
    assert "version 4" in seen["policy"] and "Return window" in seen["policy"]
    assert "fraud" not in seen["policy"].lower()  # internal docs never get in
    assert "4472" in seen["prompt"] and "lookup_order" in seen["prompt"]
