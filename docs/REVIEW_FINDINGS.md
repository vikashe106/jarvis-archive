# REVIEW_FINDINGS.md — the handoff between agents

Append-only. Each finding gets an entry. Do not delete entries, and do not edit
someone else's — add a follow-up entry underneath instead. Same discipline as
`research_ledger.jsonl`: the record of what was wrong is as valuable as the fix,
and a finding that quietly disappears teaches nobody anything.

## Template

```
### F-00N — <one-line summary>

- **Raised by:** codex | claude | human
- **Date:** YYYY-MM-DD
- **Severity:** critical | high | medium | low
  - critical = could lose money or violate a safety invariant
  - high     = produces a wrong research conclusion
  - medium   = wrong but self-evident when it happens
  - low      = style, clarity, or a latent risk
- **Location:** `path/to/file.py:LINE`
- **Claim:** what is wrong, in one or two sentences.
- **Evidence:** the failing case. Concrete inputs and the wrong output, or the
  test that fails. A claim without evidence is a hypothesis, not a finding.
- **Status:** open | accepted | disputed | fixed
- **Resolution:** filled in when closed, with the commit hash.
```

## What each agent is best pointed at

This is a division of labour, not a rule. Both agents can do both.

**Adversarial review of research code** is the highest-value use of a second
agent on this project. The repository has shipped the same split-adjustment bug
twice, and both times it passed review because the symptom was "a few unusually
good trades" rather than an exception. A reviewer specifically hunting for
look-ahead, leakage and silent data corruption is worth more here than one
writing new features.

The four questions worth asking of any research file:

1. Does every feature depend only on data at or before its own timestamp?
2. Are all price columns adjusted by the same factor?
3. Is the purge measured in the same unit as the label?
4. Would this filter behave differently on raw versus adjusted prices?

**Well-specified implementation** is the other good use: a module with a clear
contract and tests already described. Ambiguous design work goes badly when
split across agents, because both make reasonable and incompatible choices.

## Findings

<!-- Append below. Newest last. -->

### F-001 — example entry, delete once a real one exists

- **Raised by:** claude
- **Date:** 2026-09-02
- **Severity:** low
- **Location:** `docs/REVIEW_FINDINGS.md`
- **Claim:** This file needs at least one entry so the format is unambiguous.
- **Evidence:** An empty template is read differently by every reader.
- **Status:** fixed
- **Resolution:** This entry.
