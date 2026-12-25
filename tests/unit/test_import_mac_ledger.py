"""No test reads the home ledger. Exercise duplicates, correction links and privacy."""

import json

import pytest

from scripts import import_mac_ledger as importer


def sample():
    rows = [{"n": i} for i in range(1, 59)]
    rows[55]["results"] = {"affected_trials": ["H-A", "H-B"]}
    base = b"".join(importer.encode(row) + b"\n" for row in rows)
    mac = (b'{"ts":"2026-01-01","hypothesis_name":"A","report":"/Users/person/test.json","h1":NaN}\n'
           b'{"h1":NaN, "hypothesis_name":"A","ts":"2026-01-01","report":"/Users/person/test.json"}\n'
           b'{"ts":"2026-01-02","hypothesis_name":"A","passed_final_exam":true,"adopted":false}\n')
    return base, mac


def test_deduplicated_append_and_corrections(tmp_path, monkeypatch):
    base, mac = sample()
    target, source = tmp_path / "repo", tmp_path / "source"
    archive = tmp_path / "private"
    target.write_bytes(base)
    source.write_bytes(mac)
    plan = importer.plan

    def synthetic(original, source):
        return plan(original, source, base_hash=importer.sha(base), mac_hash=importer.sha(mac))

    monkeypatch.setattr(importer, "plan", synthetic)
    assert importer.merge(target, source, archive) == 4
    assert target.read_bytes() == base and not archive.exists()
    assert importer.merge(target, source, archive, append=True) == 4
    result = target.read_bytes()
    assert result.startswith(base) and source.read_bytes() == mac
    assert {p.read_bytes() for p in archive.iterdir()} == {base, mac}
    assert importer.merge(target, source, archive, append=True) == 0
    assert result == target.read_bytes()
    one, two, economic, audit = [json.loads(line) for line in result[len(base):].splitlines()]
    assert one["report"] == "test.json" and one["h1"] is None
    assert one["nonfinite_fields"] == {"/h1": "nan"}
    assert one["origin"]["line_sha256"] == importer.sha(mac.splitlines()[0])
    assert two["passed_final_exam"] and two["adopted"] is False
    assert economic["corrects"]["line"] == 45 and economic["source"]["line"] == 48
    assert audit["source"]["line"] == 56 and audit["affected_trials"] == ["H-A", "H-B"]
    assert not any("verdict" in record or "adopt" in record for record in (one, two, economic, audit))


def test_unreviewed_bytes_and_private_text_block_import():
    base, mac = sample()
    with pytest.raises(ValueError, match="unreviewed"):
        importer.plan(base, mac)
    with pytest.raises(ValueError, match="private metadata"):
        importer.normalize({"notes": "history in /Users/person/private"})


def test_refuse_source_as_destination(tmp_path):
    path = tmp_path / "ledger"
    path.write_bytes(b"")
    with pytest.raises(ValueError, match="source"):
        importer.merge(path, path, tmp_path, append=True)
