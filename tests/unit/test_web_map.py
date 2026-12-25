"""The web app's Map page: /api/map serves the checked JARVIS map."""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
if str(REPO / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO / "scripts"))

import web_features as wf


def test_map_view_serves_every_wing_and_no_errors():
    m = wf.map_view(REPO)
    json.dumps(m)  # the server sends it as JSON
    assert m["errors"] == [] and m["unmapped"] == []
    stage_ids = {s["id"] for s in m["stages"]}
    assert {w["stage"] for w in m["wings"]} <= stage_ids
    orders = [s.get("order", 99) for s in m["stages"]]
    assert orders == sorted(orders)
    w = next(w for w in m["wings"] if w["id"] == "web-app")
    assert "scripts/web_features.py" in w["files"]
    assert w["n_files"] == len(w["files"]) and "\n" not in w["summary"]
    for key in ("status", "verdict", "open", "docs", "run", "last_touched", "tests", "stale"):
        assert key in w


def test_map_route_is_wired():
    src = (REPO / "scripts" / "paper_live.py").read_text(encoding="utf-8")
    assert '"map": (300, lambda: wf.map_view())' in src
    assert '"/api/map"' in src
    js = (REPO / "scripts" / "web" / "app.js").read_text(encoding="utf-8")
    assert '"map"' in js.split("const VIEWS", 1)[1].split("\n", 1)[0]
    assert 'id="v-map"' in (REPO / "scripts" / "web" / "index.html").read_text(encoding="utf-8")
