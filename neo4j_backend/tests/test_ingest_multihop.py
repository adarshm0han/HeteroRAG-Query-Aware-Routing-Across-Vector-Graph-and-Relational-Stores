"""Record preparation for the multi-hop ingest, from a tiny in-memory corpus zip."""

import json
import zipfile

import pytest

from baseline.common import CORPUS_REVISION
from neo4j_backend import ingest_multihop
from neo4j_backend.ingest_multihop import Corpus, main, prepare, totals

TABLES = {
    "eval": {
        "title": "Players",
        "url": "https://example.org/eval",
        "header": [["Player", []], ["Club", []]],
        "data": [
            [["Ada", ["/wiki/Ada"]], ["Rockets", ["/wiki/Rockets"]]],
            [["Bea", ["/wiki/Bea", "/wiki/Gone"]], ["Comets", []]],
        ],
    },
    "other": {
        "title": "Clubs",
        "url": "https://example.org/other",
        "header": [["Club", []], ["City", []]],
        "data": [
            [["Rockets", ["/wiki/Rockets"]], ["Tempe", ["/wiki/Tempe"]]],
            [["Meteors", []], ["Mesa", []]],
        ],
    },
    "far": {
        "title": "Cities",
        "url": "https://example.org/far",
        "header": [["City", []]],
        "data": [[["Phoenix", ["/wiki/Phoenix"]]]],
    },
}
PASSAGES = {
    "eval": {
        "/wiki/Ada": "Ada plays for the Rockets.",
        "/wiki/Rockets": "The Rockets are based in Tempe.",
        "/wiki/Bea": "Bea was born in Phoenix.",
    },
    "other": {
        "/wiki/Rockets": "The Rockets are based in Tempe.",
        "/wiki/Tempe": "Tempe is a city.",
    },
    "far": {"/wiki/Phoenix": "Phoenix is the capital of Arizona."},
}


@pytest.fixture
def corpus(tmp_path):
    path = tmp_path / "corpus.zip"
    prefix = f"WikiTables-WithLinks-{CORPUS_REVISION}/"
    with zipfile.ZipFile(path, "w") as archive:
        for table_id, table in TABLES.items():
            archive.writestr(f"{prefix}tables_tok/{table_id}.json", json.dumps(table))
            archive.writestr(
                f"{prefix}request_tok/{table_id}.json", json.dumps(PASSAGES[table_id])
            )
    corpus = Corpus(path)
    yield corpus
    corpus.close()


NEIGHBORS = [
    {
        "table_id": "other",
        "table_title": "Clubs",
        "row_index": 0,
        "row_text": "Club: Rockets | City: Tempe",
        "shared_page_id": "/wiki/Rockets",
        "links": [
            {"page_id": "/wiki/Rockets", "column": "Club", "cell_text": "Rockets"}
        ],
    },
    # Rows of evaluation tables are already ingested in full.
    {"table_id": "eval", "row_index": 1, "row_text": "", "links": []},
]
MENTIONS = [
    {"source": "/wiki/Bea", "target": "/wiki/Phoenix", "surface": "Phoenix"},
    {"source": "/wiki/Bea", "target": "/wiki/Phoenix", "surface": "phoenix"},
    {"source": "/wiki/Ada", "target": "/wiki/Ada", "surface": "Ada"},
    {"source": "/wiki/Ada", "target": "/wiki/Unknown", "surface": "Unknown"},
]


def test_prepare_ingests_eval_tables_fully_and_only_listed_neighbor_rows(corpus):
    plan, stats = prepare(corpus, ["eval"], [], NEIGHBORS)
    rows = {r["row_id"]: r for r in plan["rows"]}
    assert set(rows) == {"eval:0", "eval:1", "other:0"}
    assert rows["eval:0"]["text"] == "Player: Ada | Club: Rockets"
    assert rows["other:0"]["neighbor"] and not rows["eval:0"]["neighbor"]
    assert [t["evaluation"] for t in plan["tables"]] == [True, False]
    # A link whose page has no passage text is skipped and counted.
    assert stats["missing_link_passages"] == 1
    assert not any(link["page_id"] == "/wiki/Gone" for link in plan["links"])
    passages = {p["page_id"]: p for p in plan["passages"]}
    # A shared page keeps the first table that supplied it as its source.
    assert passages["/wiki/Rockets"]["source_table_id"] == "eval"
    assert passages["/wiki/Tempe"]["source_table_id"] == "other"
    assert passages["/wiki/Ada"]["title"] == "Ada"
    assert stats["neighbor_rows"] == 1 and stats["neighbor_text_mismatches"] == 0


def test_mentions_are_deduplicated_and_missing_targets_located_in_corpus(corpus):
    plan, stats = prepare(corpus, ["eval"], MENTIONS, [])
    assert plan["mentions"] == [
        {"source": "/wiki/Bea", "target": "/wiki/Phoenix", "surface": "Phoenix"}
    ]
    phoenix = next(p for p in plan["passages"] if p["page_id"] == "/wiki/Phoenix")
    assert phoenix["source_table_id"] == "far"
    assert stats["mention_passages_added"] == 1
    # One duplicate pair, one self-loop and one page absent from the corpus.
    assert stats["mentions_skipped"] == 3
    counts = totals(plan)
    assert counts["nodes"] == 1 + 2 + 4
    assert counts["relationships"] == 2 + 3 + 1


def test_dry_run_prints_counts_without_connecting(
    corpus, tmp_path, monkeypatch, capsys
):
    (tmp_path / "tables.txt").write_text("eval\n\n# comment\neval\n")
    (tmp_path / "mentions.jsonl").write_text("\n".join(json.dumps(m) for m in MENTIONS))
    (tmp_path / "neighbor_rows.jsonl").write_text(json.dumps(NEIGHBORS[0]))

    def refuse(*args, **kwargs):
        raise AssertionError("dry run must not connect")

    import neo4j

    monkeypatch.setattr(neo4j.GraphDatabase, "driver", refuse)
    archive = corpus.archive.filename
    assert (
        main(
            [
                "--dry-run",
                "--corpus",
                archive,
                "--tables",
                str(tmp_path / "tables.txt"),
                "--mentions",
                str(tmp_path / "mentions.jsonl"),
                "--neighbor-rows",
                str(tmp_path / "neighbor_rows.jsonl"),
            ]
        )
        == 0
    )
    output = capsys.readouterr().out
    report = json.loads(output[: output.rindex("}") + 1])
    assert report["projected"]["tables"] == 2
    assert report["projected"]["mentions"] == 1
    assert "no Neo4j connection" in output


def test_replace_requires_explicit_wipe_confirmation():
    with pytest.raises(SystemExit):
        main(["--replace"])


def test_writes_are_idempotent_merges_and_wipe_is_batched(corpus):
    plan, _ = prepare(corpus, ["eval"], MENTIONS, NEIGHBORS)
    calls = []

    class Tx:
        def run(self, query, **params):
            calls.append((query, params))
            deleted = 3 if sum("DETACH DELETE" in q for q, _ in calls) == 1 else 0
            return type(
                "Result",
                (),
                {
                    "consume": lambda self: None,
                    "single": lambda self: {"deleted": deleted},
                },
            )()

    class Session:
        def run(self, query, **params):
            calls.append((query, params))
            return type("Result", (), {"consume": lambda self: None})()

        def execute_write(self, work):
            return work(Tx())

    session = Session()
    assert ingest_multihop.wipe(session, batch_size=2) == 3
    ingest_multihop.write_plan(session, plan, batch_size=2)
    writes = [q for q, p in calls if "UNWIND" in q]
    assert writes and all("MERGE" in q and " CREATE " not in q for q in writes)
    mention = next(p for q, p in calls if ":MENTIONS" in q)
    assert mention["records"][0]["target"] == "/wiki/Phoenix"
    assert any("method = 'title_match'" in q for q in writes)
    # Batches respect --batch-size.
    assert all(len(p["records"]) <= 2 for q, p in calls if "UNWIND" in q)
