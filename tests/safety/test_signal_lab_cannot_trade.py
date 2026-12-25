"""The signal lab runs unattended every night. It must be structurally unable to trade.

Same shape as the scheduler's invariant (`test_scheduler.py`), with one addition
that matters for a package rather than a single module: the check is made on the
full IMPORT CLOSURE, in a fresh interpreter. An AST scan of the lab's own source
proves the lab does not import the execution engine directly; it cannot prove
that nothing the lab imports does. A fresh process that imports the lab and then
lists `sys.modules` can.

And two things specific to an autonomous research loop:

- **It never adopts.** Running the lab end to end on a spec that passes every
  gate -- drafted by a language model, as specs are allowed to be -- leaves
  `strategy_registry.yaml` byte-for-byte untouched and writes `adopt: false`.
- **It never touches the autonomy flag.** `AUTONOMOUS_TRADING_ENABLED` does not
  appear anywhere in the lab, as a name or as a string.
"""

from __future__ import annotations

import ast
import json
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
LAB = REPO / "jarvis/research/signal_lab"
SCRIPT = REPO / "scripts/run_signal_lab.py"

FORBIDDEN_MODULE_PREFIXES = (
    "jarvis.execution",       # DecisionEngine, ExecutionEngine, journal, monitor
    "jarvis.providers.broker",  # Robinhood MCP client, OAuth, adapter
    "jarvis.apex",            # the position-taking layer
    "jarvis.risk.manager",
    "jarvis.core.pipeline",   # the order gate ledger
    "jarvis.portfolio",
)
FORBIDDEN_NAMES = {
    "ExecutionEngine", "DecisionEngine", "execute_order", "place_order",
    "place_equity_order", "submit", "submit_order", "RobinhoodBroker",
    "RobinhoodMcpClient", "RobinhoodOAuthClient", "GateLedger",
    "AUTONOMOUS_TRADING_ENABLED",
}


def _sources() -> list[Path]:
    files = [*sorted(LAB.glob("*.py")), SCRIPT]
    assert len(files) >= 6, f"expected the lab's modules, found {files}"
    return files


def violations(source: str) -> list[str]:
    found: list[str] = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.ImportFrom):
            module = node.module or ""
            if module.startswith(FORBIDDEN_MODULE_PREFIXES):
                found.append(f"imports from {module}")
            found += [f"imports {a.name}" for a in node.names if a.name in FORBIDDEN_NAMES]
        elif isinstance(node, ast.Import):
            found += [f"imports {a.name}" for a in node.names
                      if a.name.startswith(FORBIDDEN_MODULE_PREFIXES)]
        elif isinstance(node, ast.Name) and node.id in FORBIDDEN_NAMES:
            found.append(f"references {node.id}")
        elif isinstance(node, ast.Attribute) and node.attr in FORBIDDEN_NAMES:
            found.append(f"references .{node.attr}")
        elif (isinstance(node, ast.Constant) and isinstance(node.value, str)
              and "AUTONOMOUS_TRADING_ENABLED" in node.value):
            found.append("mentions the autonomy flag")
    return found


def test_the_lab_source_names_nothing_on_the_order_path() -> None:
    for path in _sources():
        assert violations(path.read_text(encoding="utf-8")) == [], path.name


def test_the_check_can_actually_fail() -> None:
    """A safety test that cannot fail is decoration."""
    assert violations("from jarvis.execution.engine import ExecutionEngine")
    assert violations("import jarvis.providers.broker.mcp_client")
    assert violations("from jarvis.apex import scan")
    assert violations("def f(b):\n    return b.place_order(1)")
    assert violations("import os\nos.environ['AUTONOMOUS_TRADING_ENABLED'] = 'true'")
    # Prose describing the invariant is not a violation of it.
    assert not violations('"""This lab holds no ExecutionEngine."""\nx = 1')


def test_the_full_import_closure_excludes_the_order_path() -> None:
    """Fresh interpreter: import the lab and its CLI, then list every module loaded."""
    probe = (
        "import importlib.util, json, sys\n"
        f"sys.path.insert(0, {str(REPO)!r})\n"
        "import jarvis.research.signal_lab.runner\n"
        f"spec = importlib.util.spec_from_file_location('lab_cli', {str(SCRIPT)!r})\n"
        "module = importlib.util.module_from_spec(spec)\n"
        "spec.loader.exec_module(module)\n"
        "print(json.dumps(sorted(sys.modules)))\n"
    )
    result = subprocess.run([sys.executable, "-c", probe], capture_output=True,
                            text=True, timeout=120, cwd=str(REPO), check=False)
    assert result.returncode == 0, result.stderr[-2000:]
    loaded = json.loads(result.stdout.strip().splitlines()[-1])
    assert "jarvis.research.signal_lab.runner" in loaded  # the probe really ran
    bad = [m for m in loaded if m.startswith(FORBIDDEN_MODULE_PREFIXES)]
    assert bad == [], f"the signal lab pulls in the order path: {bad}"
    assert not [m for m in loaded if "robinhood" in m.lower()]


def test_a_passing_llm_drafted_spec_adopts_nothing(tmp_path) -> None:
    sys.path.insert(0, str(REPO / "tests/unit"))
    import test_signal_lab as world  # the synthetic store with a planted edge

    registry_file = REPO / "strategy_registry.yaml"
    before = registry_file.read_bytes()

    paths = world.build_world(tmp_path, planted_bps_per_day=80.0)
    world.write_spec(paths, world.spec_dict(drafted_by="llm"))
    from jarvis.research.signal_lab.runner import nightly

    summary = nightly(paths, now=world.NOW)
    assert "gate PASS" in summary, summary

    assert registry_file.read_bytes() == before
    entries = [json.loads(line) for line in
               paths.ledger.read_text(encoding="utf-8").splitlines()]
    assert len(entries) == 1
    assert entries[0]["adopt"] is False
    assert entries[0]["verdict"] != "adopt"


def test_the_scheduler_runs_the_lab_after_the_close_as_a_subprocess() -> None:
    """Nightly, after the bar refresh, and only via the CLI -- never in-process."""
    import inspect

    sys.path.insert(0, str(REPO / "scripts"))
    import run_scheduler

    from jarvis.scheduler.cadence import AfterClose

    jobs = {job.name: job for job in run_scheduler.build().jobs}
    job = jobs["signal_lab"]
    assert isinstance(job.cadence, AfterClose)
    assert job.cadence.minutes_after > jobs["overnight_bars"].cadence.minutes_after
    assert job.market_hours_only is False
    source = inspect.getsource(run_scheduler.make_signal_lab_job)
    assert 'REPO / "scripts/run_signal_lab.py"' in source
    assert '"nightly"' in source


def test_the_lab_has_no_handle_on_the_strategy_registry() -> None:
    """The lab's paths are explicit, and strategy_registry.yaml is not one of them."""
    from dataclasses import fields

    from jarvis.research.signal_lab.runner import LabPaths

    default = LabPaths.default()
    for f in fields(LabPaths):
        assert "strategy_registry" not in str(getattr(default, f.name)), f.name
