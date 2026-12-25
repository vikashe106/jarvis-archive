"""Which policy fields does anything actually read?

A limit written in risk_policy.yaml, documented in CLAUDE.md and consulted by
nothing is worse than an absent one, because it is budgeted for: the operator
believes the risk is bounded and sizes accordingly. Twenty-seven fields were in
that state when this pass began.

Run it after adding any policy field:

    .\\.venv\\Scripts\\python.exe scripts\audit_policy_enforcement.py

A NO here is a starting point, not a verdict. It cannot see the two harder
failure modes -- a field with a reader that nothing feeds, and a check that
runs, is fed, and asks the wrong question. See docs/RESEARCH_FINDINGS.md,
"Limits that enforced nothing".

Not a grep for the field name in prose -- comments and docstrings mention
limits that nothing consults, which is exactly the false comfort this is meant
to remove. This walks the AST of every module under jarvis/ and collects
attribute names that are actually accessed.
"""

import ast
import pathlib
import sys

sys.path.insert(0, ".")
from jarvis.risk.policy import RiskPolicy

# Every leaf field, as section.field.
fields: dict[str, list[str]] = {}
for section, info in RiskPolicy.model_fields.items():
    ann = info.annotation
    sub = getattr(ann, "model_fields", None)
    if sub:
        fields[section] = list(sub)

accessed: set[str] = set()
for path in pathlib.Path("jarvis").rglob("*.py"):
    # policy.py is included: CostModel.estimate_cost_bps reads costs.* inside
    # the policy module itself and is called from both the risk gate and the
    # backtester, so excluding it reported four fields as unread that are not.
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"))
    except SyntaxError:
        continue
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute):
            accessed.add(node.attr)

total = unread = 0
print(f"{'section':<22} {'field':<42} read?")
print("-" * 76)
for section, names in sorted(fields.items()):
    for name in sorted(names):
        total += 1
        ok = name in accessed
        if not ok:
            unread += 1
            print(f"{section:<22} {name:<42} NO")

print("-" * 76)
print(f"{total} fields, {unread} unread, {total - unread} read")
