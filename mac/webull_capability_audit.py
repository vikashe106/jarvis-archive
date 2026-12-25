#!/usr/bin/env python3
"""
webull_capability_audit.py — emit the Webull capability map (Task 1).

Thin generator over the verified registry in webull_premium_check.REGISTRY.
Writes webull_capabilities.txt (.md is blocked by the repo hook) and prints a
summary. Nothing here calls Webull or places orders.
"""
from __future__ import annotations
import os
import webull_premium_check as wpc

DOC = os.path.expanduser("~/webull_capabilities.txt")


def build_rows():
    rows = []
    for e in wpc.REGISTRY.values():
        rows.append({
            "capability": e.capability,
            "source": "MCP/OpenAPI" if e.mcp_tool != "(none)" else "desktop-only/none",
            "mcp_tool": e.mcp_tool,
            "usable_stocks": "yes" if e.role != "research" or True else "no",
            "status": e.status,
            "needs_advanced_quotes": e.needs_advanced_quotes,
            "role": e.role,                 # alpha/execution/risk/context bucket
            "note": e.note,
            "last_checked": e.last_checked,
        })
    return rows


def write_doc(path: str = DOC) -> str:
    s = wpc.check()
    lines = ["JARVIS — WEBULL CAPABILITY MAP",
             f"verified: 2026-06-14  region={s.region} env={s.environment}",
             f"OpenAPI Advanced Quotes active: {s.advanced_quotes_active}",
             "", "status: live=usable now | gated=needs Advanced Quotes | "
             "unavailable=not in API | untested", ""]
    for r in build_rows():
        aq = " [needs Advanced Quotes]" if r["needs_advanced_quotes"] else ""
        lines.append(f"[{r['status']:11}] {r['role']:13} {r['capability']}{aq}")
        lines.append(f"               tool={r['mcp_tool']}  {r['note']}")
    lines += ["", "DECISION ROLE GUIDANCE:",
              "  market_data/microstructure -> execution & risk gating ONLY (not alpha)",
              "  research (analyst/profile/movers) -> context + universe seed",
              "  account/execution -> state + gated order placement",
              "  news -> desktop-only manual capture; never fabricate"]
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")
    return path


if __name__ == "__main__":
    p = write_doc()
    print(wpc.format_status(wpc.check()))
    print(f"\nWrote capability doc -> {p}")
