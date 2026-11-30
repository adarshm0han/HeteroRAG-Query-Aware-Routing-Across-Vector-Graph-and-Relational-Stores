"""Bounded traversal of existing Table -> TableRow -> Passage relationships."""

import re

# "table_bounded_v1" stays inside the supplied table (the published experiment).
# The default also follows derived MENTIONS edges one hop past the seed rows'
# linked passages, and reads rows of other tables that link the same passages.
LEGACY_GRAPH_POLICY = "table_bounded_v1"
GRAPH_POLICY = "multihop_mentions_cross_table_v1"
GRAPH_POLICIES = (LEGACY_GRAPH_POLICY, GRAPH_POLICY)
SECOND_HOP_LIMIT = 8
CROSS_TABLE_LIMIT = 4

SEEDS = """MATCH (t:Table {table_id:$table_id})
OPTIONAL MATCH (t)-[:HAS_ROW]->(r:TableRow)
OPTIONAL MATCH (r)-[l:LINKS_TO]->(p:Passage)
WITH t, r, l, p ORDER BY r.row_index, p.page_id, l.column, l.cell_text
WITH t, r, sum(CASE WHEN p.page_id IN $anchors THEN 1 ELSE 0 END) AS anchor_hits,
 collect(CASE WHEN p IS NULL THEN null ELSE
  {passage_id:p.page_id, column:l.column, cell_text:l.cell_text} END) AS all_links
WITH t, r, anchor_hits, all_links,
 reduce(best=size($anchors), i IN range(0,size($anchors)-1) |
  CASE WHEN any(link IN all_links WHERE link.passage_id=$anchors[i]) AND i<best THEN i ELSE best END) AS anchor_rank,
 reduce(score=0, term IN $terms | score + CASE WHEN toLower(r.text) CONTAINS term THEN 1 ELSE 0 END) AS lexical_score
ORDER BY anchor_rank, anchor_hits DESC, lexical_score DESC, r.row_index
LIMIT $seed_limit
RETURN t.title AS title, r.row_index AS row_index, r.text AS text,
 anchor_hits, all_links[..$link_limit] AS links, size(all_links)>$link_limit AS links_truncated"""

# The independent search always runs over the table. SQL seeds are a second pool,
# never a WHERE restriction on passage/lexical discovery.
SQL_SEEDS = SEEDS.replace(
    "OPTIONAL MATCH (t)-[:HAS_ROW]->(r:TableRow)",
    "OPTIONAL MATCH (t)-[:HAS_ROW]->(r:TableRow)\nWHERE r.row_index IN $seed_rows",
).replace(
    "ORDER BY anchor_rank, anchor_hits DESC, lexical_score DESC, r.row_index",
    "ORDER BY [i IN range(0,size($seed_rows)-1) WHERE $seed_rows[i]=r.row_index][0], r.row_index",
)


def combine_seeds(independent, sql):
    """Preserve every independent seed, append distinct SQL seeds within its quota."""
    records = {r["row_index"]: r for r in independent if r["row_index"] is not None}
    for record in sql:
        if record["row_index"] is not None:
            records.setdefault(record["row_index"], record)
    return list(records.values())


EXPAND = """UNWIND $seeds AS seed_index
MATCH (t:Table {table_id:$table_id})-[:HAS_ROW]->(s:TableRow {row_index:seed_index})
CALL {
 WITH t, s
 MATCH (s)-[:LINKS_TO]->(bridge:Passage)<-[:LINKS_TO]-(r:TableRow)<-[:HAS_ROW]-(t)
 WHERE r <> s
 WITH DISTINCT r, bridge
 ORDER BY r.row_index, bridge.page_id
 LIMIT $neighbor_limit
 RETURN r, bridge.page_id AS bridge_id
}
WITH DISTINCT r, seed_index, bridge_id ORDER BY r.row_index, seed_index, bridge_id
WITH r, collect({seed_row_index:seed_index, bridge_passage_id:bridge_id,
 row_index:r.row_index}) AS paths
OPTIONAL MATCH (r)-[l:LINKS_TO]->(p:Passage)
WITH r, paths, l, p ORDER BY r.row_index, p.page_id, l.column, l.cell_text
WITH r, paths, collect(CASE WHEN p IS NULL THEN null ELSE
 {passage_id:p.page_id, column:l.column, cell_text:l.cell_text} END) AS all_links
RETURN r.row_index AS row_index, r.text AS text, paths,
 all_links[..$link_limit] AS links, size(all_links)>$link_limit AS links_truncated
ORDER BY row_index"""


# Seed row -> linked passage A -[:MENTIONS]-> passage B. B is a page the seed row
# does not already link. Ranked by question terms in B's title, then by IDs.
SECOND_HOP = """UNWIND $seeds AS seed_index
MATCH (t:Table {table_id:$table_id})-[:HAS_ROW]->(s:TableRow {row_index:seed_index})
CALL {
 WITH s
 MATCH (s)-[:LINKS_TO]->(a:Passage)-[m:MENTIONS]->(b:Passage)
 WHERE NOT (s)-[:LINKS_TO]->(b)
 WITH DISTINCT a, m, b,
  reduce(score=0, term IN $terms |
   score + CASE WHEN toLower(coalesce(b.title, '')) CONTAINS term THEN 1 ELSE 0 END) AS title_score
 ORDER BY title_score DESC, a.page_id, b.page_id
 LIMIT $per_seed_limit
 RETURN a.page_id AS via_passage_id, m.surface AS surface, b.page_id AS passage_id,
  b.title AS title, b.source_table_id AS source_table_id, title_score
}
RETURN seed_index AS seed_row_index, via_passage_id, surface, passage_id, title,
 source_table_id, title_score
ORDER BY title_score DESC, seed_row_index, via_passage_id, passage_id
LIMIT $hop_limit"""

# Seed row -> linked passage <- row of ANOTHER table. Ranked by question terms in
# the other row's text, then by table/row IDs; bounded per seed and overall.
CROSS_TABLE = """UNWIND $seeds AS seed_index
MATCH (t:Table {table_id:$table_id})-[:HAS_ROW]->(s:TableRow {row_index:seed_index})
CALL {
 WITH t, s
 MATCH (s)-[:LINKS_TO]->(bridge:Passage)<-[:LINKS_TO]-(r:TableRow)<-[:HAS_ROW]-(o:Table)
 WHERE o <> t
 WITH DISTINCT o, r, bridge,
  reduce(score=0, term IN $terms |
   score + CASE WHEN toLower(r.text) CONTAINS term THEN 1 ELSE 0 END) AS lexical_score
 ORDER BY lexical_score DESC, o.table_id, r.row_index, bridge.page_id
 LIMIT $per_seed_limit
 RETURN o, r, bridge.page_id AS bridge_id, lexical_score
}
WITH o, r, max(lexical_score) AS lexical_score,
 collect({seed_row_index:seed_index, bridge_passage_id:bridge_id,
  table_id:o.table_id, row_index:r.row_index}) AS paths
ORDER BY lexical_score DESC, o.table_id, r.row_index
LIMIT $cross_limit
OPTIONAL MATCH (r)-[l:LINKS_TO]->(p:Passage)
WITH o, r, lexical_score, paths, l, p ORDER BY p.page_id, l.column, l.cell_text
WITH o, r, lexical_score, paths, collect(CASE WHEN p IS NULL THEN null ELSE
 {passage_id:p.page_id, column:l.column, cell_text:l.cell_text} END) AS all_links
RETURN o.table_id AS table_id, o.title AS table_title, r.row_index AS row_index,
 r.text AS text, coalesce(r.neighbor, false) AS neighbor, lexical_score, paths,
 all_links[..$link_limit] AS links, size(all_links)>$link_limit AS links_truncated
ORDER BY lexical_score DESC, table_id, row_index"""


def page_title(page_id):
    return page_id.rsplit("/", 1)[-1].replace("_", " ")


def query_terms(question):
    stop = {
        "what",
        "which",
        "who",
        "when",
        "where",
        "how",
        "is",
        "was",
        "were",
        "the",
        "a",
        "an",
        "of",
        "in",
        "on",
        "at",
        "to",
        "for",
        "with",
        "and",
        "that",
        "this",
        "did",
        "does",
        "from",
        "by",
        "as",
        "it",
    }
    return list(
        dict.fromkeys(
            t
            for t in re.findall(r"\w+", question.lower())
            if len(t) > 1 and t not in stop
        )
    )[:24]


def merge_paths(table_id, seeds, neighbors, limit):
    """Keep seeds first, then bounded shared-passage neighbors; retain real paths."""
    records = {}
    for record in seeds:
        records[record["row_index"]] = {
            **record,
            "paths": [
                {
                    "seed_row_index": record["row_index"],
                    "bridge_passage_id": None,
                    "row_index": record["row_index"],
                }
            ],
        }
    for record in neighbors:
        index = record["row_index"]
        if index in records:
            records[index]["paths"].extend(record["paths"])
        else:
            records[index] = {**record, "anchor_hits": 0}
    for record in records.values():
        record["links"] = sorted(
            record["links"],
            key=lambda link: (
                link["passage_id"],
                link.get("column", ""),
                link.get("cell_text", ""),
            ),
        )
        record["paths"] = sorted(
            record["paths"],
            key=lambda path: (
                path["seed_row_index"],
                path["bridge_passage_id"] or "",
                path["row_index"],
            ),
        )
    rows = [
        {
            **r,
            "table_id": table_id,
            "passage_ids": sorted({l["passage_id"] for l in r["links"]}),
        }
        for r in records.values()
    ]
    return rows[:limit], len(rows) > limit


def merge_second_hop(records, limit=SECOND_HOP_LIMIT):
    """Deduplicate row -> A -> B hops; keep the query's order, bounded."""
    hops = {}
    for record in records:
        key = (
            record["seed_row_index"],
            record["via_passage_id"],
            record["passage_id"],
        )
        hops.setdefault(
            key,
            {
                "relation": "mentions",
                "seed_row_index": record["seed_row_index"],
                "via_passage_id": record["via_passage_id"],
                "passage_id": record["passage_id"],
                # Graph passages hold no bodies; the title is all Neo4j can show.
                "title": record.get("title") or page_title(record["passage_id"]),
                "surface": record.get("surface"),
                "source_table_id": record.get("source_table_id"),
            },
        )
    values = list(hops.values())
    return values[:limit], len(values) > limit


def merge_cross_table(table_id, records, limit=CROSS_TABLE_LIMIT):
    """Rows of other tables that share a seed row's passage, with their paths."""
    rows = {}
    for record in records:
        if record["table_id"] == table_id or record["row_index"] is None:
            continue
        key = (record["table_id"], record["row_index"])
        if key in rows:
            rows[key]["paths"].extend(record["paths"])
            continue
        rows[key] = {**record, "paths": list(record["paths"])}
    merged = []
    for row in rows.values():
        links = sorted(
            row["links"],
            key=lambda link: (
                link["passage_id"],
                link.get("column", ""),
                link.get("cell_text", ""),
            ),
        )
        paths = sorted(
            {
                (p["seed_row_index"], p["bridge_passage_id"], p["row_index"]): {
                    "relation": "cross_table",
                    "seed_row_index": p["seed_row_index"],
                    "bridge_passage_id": p["bridge_passage_id"],
                    "table_id": row["table_id"],
                    "row_index": p["row_index"],
                }
                for p in row["paths"]
            }.values(),
            key=lambda p: (p["seed_row_index"], p["bridge_passage_id"]),
        )
        merged.append(
            {
                "table_id": row["table_id"],
                "table_title": row.get("table_title") or "",
                "row_index": row["row_index"],
                "text": row["text"],
                "neighbor": bool(row.get("neighbor", False)),
                "links": links,
                "links_truncated": bool(row.get("links_truncated", False)),
                "paths": paths,
                "passage_ids": sorted({l["passage_id"] for l in links}),
            }
        )
    return merged[:limit], len(merged) > limit
