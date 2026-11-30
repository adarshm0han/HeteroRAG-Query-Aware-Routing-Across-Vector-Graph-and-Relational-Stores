"""Second-hop MENTIONS and cross-table graph evidence, with fake stores/sessions."""

import copy
import json
import zipfile
from types import SimpleNamespace

import pytest

from baseline.common import CORPUS_REVISION
from routing.audit import EvidenceAudit
from routing.graph_query import (
    CROSS_TABLE,
    GRAPH_POLICY,
    LEGACY_GRAPH_POLICY,
    SECOND_HOP,
    merge_cross_table,
    merge_second_hop,
)
from routing.pipeline import Config
from routing.retrieval import retrieve
from routing.stores import LiveStores

from .fixtures import PASSAGES, QUESTION, ROWS, FakeEmbedding, FakeStores, vector

HOP = {
    "relation": "mentions",
    "seed_row_index": 0,
    "via_passage_id": "/wiki/Ada",
    "passage_id": "/wiki/Rocket_City",
    "title": "Rocket City",
    "surface": "Rocket City",
    "source_table_id": "cities",
}
CROSS = {
    "table_id": "clubs",
    "table_title": "Clubs",
    "row_index": 2,
    "text": "Member: Ada | Club: Orbiters",
    "neighbor": True,
    "links": [{"column": "Member", "cell_text": "Ada", "passage_id": "/wiki/Ada"}],
    "links_truncated": False,
    "paths": [
        {
            "relation": "cross_table",
            "seed_row_index": 0,
            "bridge_passage_id": "/wiki/Ada",
            "table_id": "clubs",
            "row_index": 2,
        }
    ],
    "passage_ids": ["/wiki/Ada"],
}
ROCKET_CITY = {
    "title": "Rocket City",
    "text": "Rocket City is the nickname of Huntsville.",
    "values": vector(0.5, 0.5),
}


def test_cypher_is_bounded_ordered_and_leaves_the_table_only_by_design():
    assert "[m:MENTIONS]" in SECOND_HOP and "LIMIT $per_seed_limit" in SECOND_HOP
    assert "LIMIT $hop_limit" in SECOND_HOP
    assert "NOT (s)-[:LINKS_TO]->(b)" in SECOND_HOP
    assert "ORDER BY title_score DESC, a.page_id, b.page_id" in SECOND_HOP
    assert "WHERE o <> t" in CROSS_TABLE and "LIMIT $cross_limit" in CROSS_TABLE
    assert "all_links[..$link_limit]" in CROSS_TABLE
    for query in (SECOND_HOP, CROSS_TABLE):
        assert "{table_id:$table_id}" in query and "UNWIND $seeds" in query


def test_second_hop_merge_deduplicates_bounds_and_falls_back_to_page_title():
    records = [
        {**HOP, "title": None},
        dict(HOP),
        {**HOP, "passage_id": "/wiki/B", "title": "B"},
    ]
    hops, truncated = merge_second_hop(records, limit=1)
    assert truncated and len(hops) == 1
    assert hops[0]["title"] == "Rocket City" and hops[0]["relation"] == "mentions"
    hops, truncated = merge_second_hop(records)
    assert [h["passage_id"] for h in hops] == ["/wiki/Rocket_City", "/wiki/B"]
    assert not truncated


def test_cross_table_merge_drops_own_table_merges_paths_and_sorts_links():
    base = {
        "table_id": "clubs",
        "table_title": "Clubs",
        "row_index": 2,
        "text": CROSS["text"],
        "links": [
            {"passage_id": "/wiki/Z", "column": "Club", "cell_text": "Z"},
            {"passage_id": "/wiki/Ada", "column": "Member", "cell_text": "Ada"},
        ],
        "paths": [
            {"seed_row_index": 1, "bridge_passage_id": "/wiki/Ada", "row_index": 2}
        ],
    }
    second = {
        **base,
        "paths": [
            {"seed_row_index": 0, "bridge_passage_id": "/wiki/Ada", "row_index": 2}
        ],
    }
    own = {**base, "table_id": "synthetic-table"}
    rows, truncated = merge_cross_table("synthetic-table", [base, second, own])
    assert not truncated and len(rows) == 1
    row = rows[0]
    assert [p["seed_row_index"] for p in row["paths"]] == [0, 1]
    assert all(p["relation"] == "cross_table" for p in row["paths"])
    assert [l["passage_id"] for l in row["links"]] == ["/wiki/Ada", "/wiki/Z"]
    assert row["passage_ids"] == ["/wiki/Ada", "/wiki/Z"] and not row["neighbor"]


def graph_stores(monkeypatch, responses):
    import neo4j

    queries = []

    class Session:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def run(self, query, **params):
            queries.append((query.text, params))
            for marker, records in responses:
                if marker in query.text:
                    return SimpleNamespace(data=lambda records=records: records)
            return SimpleNamespace(data=list)

    class Driver:
        def session(self, **kwargs):
            return Session()

        def close(self):
            pass

    monkeypatch.setattr(neo4j.GraphDatabase, "driver", lambda *a, **k: Driver())
    stores = LiveStores(
        {"NEO4J_URI": "unused", "NEO4J_USERNAME": "u", "NEO4J_PASSWORD": "p"}, ["neo4j"]
    )
    return stores, queries


SEED = {
    "title": "Scores",
    "row_index": 0,
    "text": ROWS[0]["text"],
    "links": ROWS[0]["links"],
    "anchor_hits": 1,
}


def test_live_graph_runs_bounded_multihop_queries_only_when_enabled(monkeypatch):
    responses = [
        ("[m:MENTIONS]", [{**HOP, "title_score": 1}]),
        ("WHERE o <> t", [{**CROSS, "paths": CROSS["paths"], "lexical_score": 1}]),
        ("MATCH (t:Table {table_id:$table_id})\nOPTIONAL", [SEED]),
    ]
    stores, queries = graph_stores(monkeypatch, responses)
    result = stores.graph_table("synthetic-table", question="Ada club", multihop=True)
    assert [e["operation"] for e in stores.events] == [
        "select_seeds",
        "expand_shared_passages",
        "follow_mentions",
        "cross_table_rows",
    ]
    hop_params = next(p for q, p in queries if "[m:MENTIONS]" in q)
    assert hop_params["seeds"] == [0] and hop_params["terms"] == ["ada", "club"]
    assert hop_params["hop_limit"] == hop_params["per_seed_limit"] + 1
    assert result["second_hop"][0]["passage_id"] == "/wiki/Rocket_City"
    assert result["cross_table_rows"][0]["table_id"] == "clubs"
    assert result["graph"]["multihop"]["enabled"] is True
    assert result["graph"]["multihop"]["mentions_method"] == "title_match"

    stores, queries = graph_stores(monkeypatch, responses)
    legacy = stores.graph_table("synthetic-table", question="Ada club")
    assert not any("MENTIONS" in q or "o <> t" in q for q, _ in queries)
    assert legacy["second_hop"] == [] and legacy["cross_table_rows"] == []


class MultihopStores(FakeStores):
    def graph_table(self, table_id, anchors=(), **kwargs):
        self.multihop = kwargs.get("multihop")
        table = super().graph_table(table_id, anchors, **kwargs)
        table["graph"] = {"seed_rows": [0]}
        if self.multihop:
            table.update(
                second_hop=[dict(HOP)], cross_table_rows=[copy.deepcopy(CROSS)]
            )
        return table

    def passages(self, ids):
        result = super().passages(ids)
        if "/wiki/Rocket_City" in ids:
            result["records"]["/wiki/Rocket_City"] = copy.deepcopy(ROCKET_CITY)
            result["missing_ids"].remove("/wiki/Rocket_City")
        return result


def test_second_hop_bodies_come_from_pinecone_and_cross_rows_join_neo4j_ranking():
    stores = MultihopStores(["neo4j", "pinecone"])
    result = retrieve(QUESTION, stores, FakeEmbedding())
    assert stores.multihop is True and result["graph_policy"] == GRAPH_POLICY
    records = result["candidate_records"]
    passage = records["/wiki/Rocket_City"]
    assert passage["text"] == ROCKET_CITY["text"] and passage["sources"] == ["pinecone"]
    assert passage["graph_paths"][0]["via_passage_id"] == "/wiki/Ada"
    assert passage["source_table_id"] == "cities"
    assert "/wiki/Rocket_City" in result["rankings"]["neo4j"]
    cross = records["row:clubs:2"]
    assert cross["table_id"] == "clubs" and cross["sources"] == ["neo4j"]
    assert cross["graph_paths"][0]["relation"] == "cross_table"
    # Ranked after the seed row, alternating with the remaining in-table rows.
    rows = [k for k in result["rankings"]["neo4j"] if k.startswith("row:")]
    assert rows == ["row:synthetic-table:0", "row:synthetic-table:1", "row:clubs:2"]
    assert (
        records["row:synthetic-table:0"]["graph_mentions"][0]["title"] == "Rocket City"
    )
    assert result["graph_multihop"]["cross_table_rows"] == ["row:clubs:2"]
    assert all(set(i["sources"]) <= {"neo4j", "pinecone"} for i in result["items"])


def test_without_pinecone_the_second_hop_is_only_a_title_on_the_seed_row():
    stores = MultihopStores(["neo4j"])
    result = retrieve(QUESTION, stores, FakeEmbedding())
    records = result["candidate_records"]
    assert not any(r["kind"] == "passage" for r in records.values())
    assert records["row:synthetic-table:0"]["graph_mentions"] == [
        {
            "via_passage_id": "/wiki/Ada",
            "passage_id": "/wiki/Rocket_City",
            "title": "Rocket City",
            "surface": "Rocket City",
        }
    ]
    assert any(item["id"] == "row:clubs:2" for item in result["items"])
    assert {s for item in result["items"] for s in item["sources"]} == {"neo4j"}


def test_legacy_policy_reproduces_in_table_graph_evidence():
    legacy = retrieve(
        QUESTION,
        MultihopStores(["neo4j", "pinecone"]),
        FakeEmbedding(),
        graph_policy=LEGACY_GRAPH_POLICY,
    )
    plain = retrieve(QUESTION, FakeStores(["neo4j", "pinecone"]), FakeEmbedding())
    assert legacy["graph_policy"] == LEGACY_GRAPH_POLICY
    assert legacy["graph_multihop"] is None
    assert legacy["candidate_evidence_sha256"] == plain["candidate_evidence_sha256"]
    assert legacy["rankings"] == plain["rankings"]
    with pytest.raises(ValueError, match="graph policy"):
        retrieve(QUESTION, FakeStores(["neo4j"]), FakeEmbedding(), graph_policy="x")
    with pytest.raises(ValueError, match="graph policy"):
        Config(graph_policy="x")
    assert Config().graph_policy == GRAPH_POLICY


def test_pipeline_keeps_source_invariants_with_multihop_evidence():
    from routing.router import FixedRouter

    from .fixtures import FakeReader, FakeTokenizer
    from .test_pipeline import Pipeline

    app = Pipeline(
        FixedRouter("neo4j"),
        lambda allowed: MultihopStores(allowed),
        FakeEmbedding(),
        FakeReader(),
        FakeTokenizer(),
    )
    result = app.run(QUESTION)
    assert result["status"] in ("completed", "empty_evidence")
    assert result["retrieval"]["graph_policy"] == GRAPH_POLICY


def multihop_archive(tmp_path):
    path = tmp_path / "corpus.zip"
    prefix = f"WikiTables-WithLinks-{CORPUS_REVISION}/"
    files = {
        "tables_tok/synthetic-table.json": {
            "header": [["Player", []], ["Points", []]],
            "data": [
                [["Ada", ["/wiki/Ada"]], ["7", []]],
                [["Bea", ["/wiki/Bea"]], ["3", []]],
            ],
        },
        "request_tok/synthetic-table.json": {
            pid: p["text"] for pid, p in PASSAGES.items()
        },
        "tables_tok/clubs.json": {
            "header": [["Member", []], ["Club", []]],
            "data": [
                [["Cy", []], ["Novas", []]],
                [["Di", []], ["Novas", []]],
                [["Ada", ["/wiki/Ada"]], ["Orbiters", []]],
            ],
        },
        "request_tok/cities.json": {"/wiki/Rocket_City": ROCKET_CITY["text"]},
    }
    with zipfile.ZipFile(path, "w") as archive:
        for name, value in files.items():
            archive.writestr(prefix + name, json.dumps(value))
    return path


def test_source_audit_verifies_cross_table_rows_and_second_hop_pages(tmp_path):
    result = retrieve(QUESTION, MultihopStores(["neo4j", "pinecone"]), FakeEmbedding())
    records = result["candidate_records"]
    items = [
        records[k]
        for k in ("row:synthetic-table:0", "row:clubs:2", "/wiki/Rocket_City")
    ]
    audit = EvidenceAudit(multihop_archive(tmp_path))
    try:
        assert audit.check(QUESTION["table_id"], items) == {
            "passed": True,
            "rows": 1,
            "passages": 1,
            "cross_table_rows": 1,
        }
        bad = copy.deepcopy(items)
        bad[1]["graph_paths"][0]["bridge_passage_id"] = "/wiki/Bea"
        with pytest.raises(ValueError, match="absent"):
            audit.check(QUESTION["table_id"], bad)
        bad = copy.deepcopy(items)
        del bad[1]["graph_paths"]
        with pytest.raises(ValueError, match="outside the supplied"):
            audit.check(QUESTION["table_id"], bad)
        bad = copy.deepcopy(items)
        bad[2]["text"] = "Altered"
        with pytest.raises(ValueError, match="Passage text"):
            audit.check(QUESTION["table_id"], bad)
        bad = copy.deepcopy(items)
        bad[0]["graph_mentions"][0]["via_passage_id"] = "/wiki/Bea"
        with pytest.raises(ValueError, match="Second hop"):
            audit.check(QUESTION["table_id"], bad)
    finally:
        audit.close()
