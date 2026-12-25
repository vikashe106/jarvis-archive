# Numerical evidence audit

**HIGH, reproduced offline at 949c774.** In `jarvis/research/note.py`, the checker pooled magnitudes across the entire bundle and source strings. A marker anywhere on a line suppressed all checks. This could label a false research claim as supported. The checker has no order authority.

## Adversarial evidence

The synthetic subject AAA has a signed test value of −$15 under `price`. Its citation mentions 104 weekly returns. BBB has a P/E of 25x. These are parser fixtures. The original checker accepted every row below. The revised checker rejects the first seven and accepts both positive controls.

| Input | Reason |
|---|---|
| `Price $15` | Sign reversed |
| `Price $25` | Peer multiple reused as money |
| `Price $104` | Number copied from citation metadata |
| `Price $999 and margin UNKNOWN` | Unrelated marker |
| `Price $15 and ASSUMPTION: 5%` | A second claim has a marker |
| `> Price $123` | Markdown quotation |
| `Price 25x` | Wrong unit and metric |
| `Price -$15` | Signed amount |
| `Price $-15` | Alternate sign position |

Run the offline regression suite from the repository root with `python -m pytest -p no:asyncio tests/unit/test_research_note.py tests/unit/test_holdings_review.py`. The targeted run passed all 60 tests. It includes SEC/vendor substitution, EUR/USD substitution, fiscal-year edits, JSON round trips, unsupported numeric formats, changes to each bound field and swapped pipeline cells even when the report manifest was built from the faulty render.

## Scope and residual uncertainty

* New bundles bind the subject, key, signed value, unit, currency, available period, source, ingestion time and display transformation or known formula. Upstream provider retrieval times are unavailable in the current valuation objects. They remain null. An ingestion timestamp cannot establish freshness. Missing fiscal periods also remain null.
* Generated note sections must reproduce the renderer. For editable prose use one evidence key and value per line, for example `AAA price -$15`. An `UNVERIFIED:` or `ASSUMPTION:` prefix covers one numeric claim. Free-form prose may need explicit keys. This is a limited numeric grammar and cannot validate arbitrary language.
* Pipeline and holdings reports have line digests plus independent keyed checks on the main position, valuation, portfolio and stress rows. Ancillary text, macro rows, thresholds and headline quotations have integrity checks only. The checker cannot establish that a headline is true or independently reconstruct a valuation. Regenerate legacy portfolio reports before checking them.
* The digest detects accidental drift between trusted artifacts. Anyone able to rewrite both artifacts can recompute it. The masked account suffix and evidence filename are excluded from report digests. This check cannot authenticate an account.
