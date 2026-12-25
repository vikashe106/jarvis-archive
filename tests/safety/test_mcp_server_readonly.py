"""The JARVIS MCP server exposes research only: no tool may reach an order path.

Invariants 4 and 5 in tool form. If a tool is added whose name, description or
source suggests placing, cancelling, reviewing or previewing an order, or that
imports the execution engine or a broker write path, this fails and the tool is
wrong, not the test.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

pytest.importorskip("mcp")

from jarvis import mcp_server  # noqa: E402

FORBIDDEN_WORDS = re.compile(r"\b(place|cancel|submit|preview|review_order|execute|buy_|sell_|order_|trade_)\w*",
                             re.IGNORECASE)


def _tools():
    # The registry, read synchronously: an asyncio loop on Windows opens a local
    # socket pair, which conftest.py's network guard rightly refuses.
    return mcp_server.server._tool_manager.list_tools()


def test_no_tool_name_suggests_an_order_action():
    names = [t.name for t in _tools()]
    assert names, "server exposes no tools"
    bad = [n for n in names if FORBIDDEN_WORDS.search(n)]
    assert bad == [], f"order-like tool names: {bad}"


def test_every_tool_is_annotated_read_only():
    for t in _tools():
        assert t.annotations is not None and t.annotations.read_only_hint is True, t.name
        assert t.annotations.destructive_hint is False, t.name


def test_server_source_never_touches_execution_or_broker_writes():
    src = Path(mcp_server.__file__).read_text(encoding="utf-8")
    for pattern in ("jarvis.execution", "ExecutionEngine", "allow_writes=True", "place_", "cancel_",
                    "submit_order", "RobinhoodBroker", "paper_trade", "paper_live", "webull_sdk_execution"):
        assert pattern not in src, pattern


def test_mac_tools_are_served_from_the_same_server():
    names = {t.name for t in _tools()}
    expected = {"market_regime", "scan_market", "swing_proposal", "stress_test_portfolio",
                "position_exit_check", "honest_ledger", "evaluate_stock_swing", "evaluate_stock"}
    missing = expected - names
    assert not missing, f"merged server is missing {sorted(missing)}"
    assert set(mcp_server.MAC_TOOLS) <= names


def test_mac_server_source_never_touches_order_paths():
    mac_src = (Path(mcp_server.__file__).resolve().parents[1] / "mac"
               / "jarvis_mcp_server.py").read_text(encoding="utf-8")
    for pattern in ("jarvis.execution", "ExecutionEngine", "place_equity_order", "place_order",
                    "cancel_order", "submit_order", "RobinhoodBroker", "webull_sdk_execution",
                    "import sandbox_executor", "from sandbox_executor"):
        assert pattern not in mac_src, pattern


def test_cli_wrapper_refuses_nothing_silently(monkeypatch):
    calls = []

    def fake_main(argv):
        calls.append(argv)
        print("ok output")
        return 3

    import jarvis.cli.main as cli

    monkeypatch.setattr(cli, "main", fake_main)
    out = mcp_server.value("vst", peers="NRG,CEG")
    assert calls == [["value", "VST", "--peers", "NRG,CEG"]]
    assert "ok output" in out and "[exit code 3]" in out
