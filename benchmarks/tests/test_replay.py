"""Replay must leave the baseline database and its original scores untouched."""

import json
from pathlib import Path
import sqlite3

import pytest

from benchmarks.contracts import canonical, digest
from benchmarks.replay import replay


def test_replay_preserves_baseline_and_persists_an_independent_evaluation(tmp_path):
    source = tmp_path / "source.sqlite3"
    plan = {"commits": {"only": "commit"}, "settings": {"name_similarity": 88}}
    image = {"sha256": "a" * 64}
    item = {"normalized_name": "Leche", "quantity": 1, "weight_kg": None, "line_total": 1, "subcategory_id": 3}
    ticket = {"purchase_location": "Tienda", "purchase_date": None, "items": [item]}
    response = canonical({"media_type": "image/png", "size_bytes": 60, "width": 10, "height": 20, "extraction": ticket})
    with sqlite3.connect(source) as db:
        db.executescript(Path(__file__).parents[1].joinpath("schema.sql").read_text(encoding="utf-8"))
        db.execute("INSERT INTO experiments VALUES('exp','2026','dataset',?,?,'complete',NULL,NULL)",
                   (canonical(plan), digest(plan)))
        db.execute("INSERT INTO architectures VALUES('only','branch')")
        db.execute("INSERT INTO versions VALUES('v','only','branch','commit','{}',?)",
                   (canonical([{"id": 1, "subcategories": [{"id": 3}]}]),))
        db.execute("INSERT INTO tickets VALUES(1,'dataset','ticket',?,NULL,NULL)", (canonical(image),))
        db.execute("INSERT INTO runs VALUES(1,'exp','v',1,1,0,'complete')")
        db.execute("""INSERT INTO attempts(id,run_id,number,batch,started_ns,started_monotonic_ns,status,
                      response,http_schema_valid) VALUES('attempt',1,1,'batch',1,1,'ok',?,1)""", (response,))
        db.execute("INSERT INTO evaluations VALUES(1,'attempt','2026','{}')")
    db.close()
    original = source.read_bytes()
    reference = tmp_path / "ground_truth.json"
    reference.write_text(canonical({"schema_version": 1, "receipts": [ticket | image | {"image_sha256": image["sha256"],
                                                                                      "items_complete": True}]}),
                         encoding="utf-8")
    destination = tmp_path / "replay"
    report = replay(source, "exp", reference, destination, "provisional")
    assert report["architectures"]["only"]["source_evaluated_runs"] == 1
    assert report["architectures"]["only"]["all"]["fields"]["subcategory"]["accuracy"] == 1
    assert source.read_bytes() == original
    assert (destination / "ground_truth.json").read_bytes() == reference.read_bytes()
    with sqlite3.connect(destination / "evaluation.sqlite3") as db:
        assert db.execute("SELECT id FROM evaluation").fetchone()[0] == report["evaluation"]
        score = json.loads(db.execute("SELECT score_json FROM scores WHERE attempt_id='attempt'").fetchone()[0])
        assert score["perfect_on_verifiable_fields"]
        assert score["header"]["date"] is None
    db.close()
    with pytest.raises(FileExistsError):
        replay(source, "exp", reference, destination, "provisional")
    changed = json.loads(reference.read_bytes())
    changed["receipts"][0]["image_sha256"] = "b" * 64
    reference.write_text(canonical(changed), encoding="utf-8")
    with pytest.raises(ValueError, match="cover exactly"):
        replay(source, "exp", reference, tmp_path / "unmatched", "provisional")
    assert source.read_bytes() == original
