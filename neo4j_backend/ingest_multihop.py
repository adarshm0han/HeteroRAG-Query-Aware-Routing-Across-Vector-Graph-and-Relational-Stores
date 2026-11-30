"""Ingest evaluation tables, derived MENTIONS edges and cross-table neighbor rows.

Reads the pinned corpus archive directly (no extraction) and the offline files in
artifacts/graph-multihop/. Every write is a batched UNWIND/MERGE, so reruns are
idempotent. MENTIONS edges come from title matching, not Wikipedia hyperlinks.
"""

from __future__ import annotations

import argparse
import json
import zipfile
from pathlib import Path

from baseline.common import CORPUS_REVISION, REPO
from neo4j_backend.config import neo4j_config
from neo4j_backend.ingest_hybridqa_subset import chunks, create_constraints

DEFAULT_CORPUS = REPO / "postgres" / "data" / "corpus.zip"
DEFAULT_DATA = REPO / "artifacts" / "graph-multihop"
# Aura Free refuses writes beyond these totals; check before writing anything.
AURA_FREE_NODES = 200_000
AURA_FREE_RELATIONSHIPS = 400_000


class Corpus:
    """Read tables_tok/request_tok JSON straight from the pinned corpus zip."""

    def __init__(self, path):
        self.archive = zipfile.ZipFile(path)
        self.prefix = f"WikiTables-WithLinks-{CORPUS_REVISION}/"

    def read(self, folder, table_id):
        return json.loads(
            self.archive.read(f"{self.prefix}{folder}/{table_id}.json")
        )

    def locate(self, page_ids):
        """Find each page in the first request_tok file (by name) that holds it."""
        wanted, found = set(page_ids), {}
        folder = self.prefix + "request_tok/"
        names = sorted(
            n for n in self.archive.namelist()
            if n.startswith(folder) and n.endswith(".json")
        )
        for name in names:
            if not wanted:
                break
            passages = json.loads(self.archive.read(name))
            for page_id in wanted & passages.keys():
                found[page_id] = (name[len(folder):-len(".json")], passages[page_id])
            wanted -= found.keys()
        return found

    def close(self):
        self.archive.close()


def read_table_ids(path: Path):
    ids = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            ids.append(line)
    return list(dict.fromkeys(ids))


def read_jsonl(path: Path):
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def page_title(page_id):
    return page_id.rsplit("/", 1)[-1].replace("_", " ")


def table_records(table_id, table_data, passage_data, row_indices=None):
    """Rows (all, or only row_indices), their links and linked passages.

    Row text uses the same "Header: cell | ..." form the source audit expects.
    Links to pages without passage text are skipped and counted.
    """
    headers = [str(cell[0]) for cell in table_data["header"]]
    wanted = None if row_indices is None else set(row_indices)
    rows, links, passages, missing = [], [], {}, 0

    for row_index, cells in enumerate(table_data["data"]):
        if wanted is not None and row_index not in wanted:
            continue
        row_id = f"{table_id}:{row_index}"
        values = []
        for column_index, (cell_text, cell_links) in enumerate(cells):
            column = headers[column_index]
            values.append(f"{column}: {cell_text}")
            for page_id in cell_links:
                if page_id not in passage_data:
                    missing += 1
                    continue
                links.append({
                    "row_id": row_id,
                    "page_id": page_id,
                    "column": column,
                    "cell_text": str(cell_text),
                })
                passages.setdefault(page_id, {
                    "page_id": page_id,
                    "title": page_title(page_id),
                    "text_length": len(passage_data[page_id]),
                    "source_table_id": table_id,
                })
        rows.append({
            "row_id": row_id,
            "table_id": table_id,
            "row_index": row_index,
            "text": " | ".join(values),
        })

    table = {
        "table_id": table_id,
        "title": table_data["title"],
        "url": table_data.get("url", ""),
        "headers": headers,
    }
    return table, rows, list(passages.values()), links, missing


def prepare(corpus, table_ids, mentions, neighbor_rows, locate=True):
    """Build every record to write, without touching Neo4j."""
    plan = {"tables": [], "rows": [], "passages": {}, "links": [], "mentions": []}
    stats = {
        "evaluation_tables": 0,
        "neighbor_tables": 0,
        "neighbor_rows": 0,
        "neighbor_text_mismatches": 0,
        "missing_link_passages": 0,
        "mentions_input": len(mentions),
        "mentions_skipped": 0,
        "mention_passages_added": 0,
    }

    def add(table, rows, passages, links, missing, evaluation, neighbor):
        plan["tables"].append({**table, "evaluation": evaluation})
        plan["rows"].extend({**r, "neighbor": neighbor} for r in rows)
        for passage in passages:
            # The first table (in processing order) holding a page is its source.
            plan["passages"].setdefault(passage["page_id"], passage)
        plan["links"].extend(links)
        stats["missing_link_passages"] += missing

    for table_id in table_ids:
        add(
            *table_records(
                table_id,
                corpus.read("tables_tok", table_id),
                corpus.read("request_tok", table_id),
            ),
            evaluation=True,
            neighbor=False,
        )
        stats["evaluation_tables"] += 1

    # Only the listed rows of other tables; evaluation tables are already complete.
    evaluation = set(table_ids)
    by_table = {}
    for record in neighbor_rows:
        if record["table_id"] not in evaluation:
            by_table.setdefault(record["table_id"], {})[record["row_index"]] = record
    for table_id in sorted(by_table):
        listed = by_table[table_id]
        table, rows, passages, links, missing = table_records(
            table_id,
            corpus.read("tables_tok", table_id),
            corpus.read("request_tok", table_id),
            row_indices=listed,
        )
        # The corpus is authoritative; count rows whose offline text disagrees.
        stats["neighbor_text_mismatches"] += sum(
            1 for r in rows
            if listed[r["row_index"]].get("row_text") not in (None, r["text"])
        )
        add(table, rows, passages, links, missing, evaluation=False, neighbor=True)
        stats["neighbor_tables"] += 1
        stats["neighbor_rows"] += len(rows)

    edges = {}
    for record in sorted(
        mentions, key=lambda m: (m["source"], m["target"], m.get("surface", ""))
    ):
        if record["source"] != record["target"]:
            edges.setdefault((record["source"], record["target"]), record)
    stats["mentions_skipped"] += len(mentions) - len(edges)
    absent = {p for pair in edges for p in pair} - plan["passages"].keys()
    found = corpus.locate(absent) if absent and locate else {}
    for page_id, (table_id, text) in sorted(found.items()):
        plan["passages"][page_id] = {
            "page_id": page_id,
            "title": page_title(page_id),
            "text_length": len(text),
            "source_table_id": table_id,
        }
    stats["mention_passages_added"] = len(found)
    for (source, target), record in edges.items():
        if source in plan["passages"] and target in plan["passages"]:
            plan["mentions"].append({
                "source": source,
                "target": target,
                "surface": record.get("surface", ""),
            })
        else:
            stats["mentions_skipped"] += 1

    plan["passages"] = list(plan["passages"].values())
    return plan, stats


def totals(plan):
    nodes = len(plan["tables"]) + len(
        {r["row_id"] for r in plan["rows"]}
    ) + len(plan["passages"])
    relationships = (
        len({r["row_id"] for r in plan["rows"]})
        + len({(l["row_id"], l["page_id"], l["column"]) for l in plan["links"]})
        + len(plan["mentions"])
    )
    return {
        "tables": len(plan["tables"]),
        "rows": len({r["row_id"] for r in plan["rows"]}),
        "passages": len(plan["passages"]),
        "links": len(plan["links"]),
        "mentions": len(plan["mentions"]),
        "nodes": nodes,
        "relationships": relationships,
    }


TABLES = """
UNWIND $records AS rec
MERGE (t:Table {table_id: rec.table_id})
SET t.title = rec.title,
    t.url = rec.url,
    t.headers = rec.headers,
    t.evaluation = rec.evaluation OR coalesce(t.evaluation, false)
"""

# An evaluation row is never downgraded to a neighbor row by a later run.
ROWS = """
UNWIND $records AS rec
MATCH (t:Table {table_id: rec.table_id})
MERGE (r:TableRow {row_id: rec.row_id})
SET r.row_index = rec.row_index,
    r.text = rec.text,
    r.table_id = rec.table_id,
    r.neighbor = CASE WHEN rec.neighbor THEN coalesce(r.neighbor, true) ELSE false END
MERGE (t)-[:HAS_ROW]->(r)
"""

PASSAGES = """
UNWIND $records AS rec
MERGE (p:Passage {page_id: rec.page_id})
SET p.title = rec.title,
    p.text_length = rec.text_length,
    p.source_table_id = coalesce(p.source_table_id, rec.source_table_id)
"""

LINKS = """
UNWIND $records AS rec
MATCH (r:TableRow {row_id: rec.row_id})
MATCH (p:Passage {page_id: rec.page_id})
MERGE (r)-[rel:LINKS_TO {column: rec.column, page_id: rec.page_id}]->(p)
SET rel.cell_text = rec.cell_text
"""

MENTIONS = """
UNWIND $records AS rec
MATCH (a:Passage {page_id: rec.source})
MATCH (b:Passage {page_id: rec.target})
MERGE (a)-[m:MENTIONS]->(b)
SET m.surface = rec.surface,
    m.method = 'title_match'
"""

WIPE = """
MATCH (n)
WITH n LIMIT $limit
DETACH DELETE n
RETURN count(*) AS deleted
"""


def write_all(session, query, records, batch_size):
    for batch in chunks(records, batch_size):
        session.execute_write(
            lambda tx, batch=batch: tx.run(query, records=batch).consume()
        )


def wipe(session, batch_size=5000):
    deleted = 0
    while True:
        count = session.execute_write(
            lambda tx: tx.run(WIPE, limit=batch_size).single()["deleted"]
        )
        deleted += count
        if not count:
            return deleted


def write_plan(session, plan, batch_size):
    create_constraints(session)
    write_all(session, TABLES, plan["tables"], batch_size)
    write_all(session, ROWS, plan["rows"], batch_size)
    write_all(session, PASSAGES, plan["passages"], batch_size)
    write_all(session, LINKS, plan["links"], batch_size)
    write_all(session, MENTIONS, plan["mentions"], batch_size)


def graph_counts(session):
    nodes = session.run("MATCH (n) RETURN count(n) AS n").single()["n"]
    relationships = {
        r["type"]: r["n"]
        for r in session.run(
            "MATCH ()-[r]->() RETURN type(r) AS type, count(r) AS n ORDER BY type"
        )
    }
    return nodes, relationships


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS)
    parser.add_argument("--tables", type=Path, default=DEFAULT_DATA / "tables.txt")
    parser.add_argument(
        "--mentions", type=Path, default=DEFAULT_DATA / "mentions.jsonl"
    )
    parser.add_argument(
        "--neighbor-rows", type=Path, default=DEFAULT_DATA / "neighbor_rows.jsonl"
    )
    parser.add_argument("--batch-size", type=int, default=500)
    parser.add_argument("--limit", type=int, help="Only the first N tables (testing)")
    parser.add_argument("--dry-run", action="store_true", help="Count; never connect")
    parser.add_argument(
        "--replace",
        action="store_true",
        help="Delete EVERY node and relationship first (Aura Free size cap)",
    )
    parser.add_argument(
        "--confirm-wipe",
        action="store_true",
        help="Required with --replace; acknowledges the whole graph is deleted",
    )
    parser.add_argument(
        "--ignore-size-limit",
        action="store_true",
        help="Write even if the projected graph exceeds Aura Free's limits",
    )
    args = parser.parse_args(argv)
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    if args.replace and not args.confirm_wipe:
        parser.error("--replace deletes the whole graph; add --confirm-wipe")

    table_ids = read_table_ids(args.tables)
    if args.limit is not None:
        table_ids = table_ids[: args.limit]
    corpus = Corpus(args.corpus)
    try:
        plan, stats = prepare(
            corpus,
            table_ids,
            read_jsonl(args.mentions),
            read_jsonl(args.neighbor_rows),
        )
    finally:
        corpus.close()
    projected = totals(plan)
    print(json.dumps({"input": stats, "projected": projected}, indent=2))
    over = (
        projected["nodes"] > AURA_FREE_NODES
        or projected["relationships"] > AURA_FREE_RELATIONSHIPS
    )
    if over:
        print(
            f"WARNING: exceeds Aura Free ({AURA_FREE_NODES:,} nodes / "
            f"{AURA_FREE_RELATIONSHIPS:,} relationships)."
        )
    if args.dry_run:
        print("Dry run: no Neo4j connection was made.")
        return 0
    if over and not args.ignore_size_limit:
        raise SystemExit("Refusing to write; use --limit or --ignore-size-limit.")

    from neo4j import GraphDatabase

    cfg = neo4j_config()
    if not cfg.password:
        raise RuntimeError("Set NEO4J_PASSWORD (or .env.neo4j) before ingestion.")
    with GraphDatabase.driver(cfg.uri, auth=(cfg.user, cfg.password)) as driver:
        driver.verify_connectivity()
        with driver.session(database=cfg.database) as session:
            if args.replace:
                print(f"Deleted nodes: {wipe(session):,}")
            write_plan(session, plan, args.batch_size)
            nodes, relationships = graph_counts(session)
    print(json.dumps({"nodes": nodes, "relationships": relationships}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
