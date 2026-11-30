"""Execute exactly one selected subset. Source labels describe the text's origin."""

from time import perf_counter

from baseline.common import object_hash
from baseline.retrieval import link_set

from . import row_selection
from .fusion import fuse, interleave
from .graph_query import GRAPH_POLICIES, GRAPH_POLICY, LEGACY_GRAPH_POLICY
from .passage_selection import VERSION as PASSAGE_POLICY
from .passage_selection import candidate_links, passage_order
from .row_selection import reserve_passages, row_order


def retrieve(
    question,
    stores,
    embedding,
    row_k=8,
    passage_k=12,
    fusion="rrf",
    weights=None,
    graph_policy=GRAPH_POLICY,
):
    if graph_policy not in GRAPH_POLICIES:
        raise ValueError("Unknown graph policy")
    started = perf_counter()
    selected = stores.allowed
    text, tid = question["question"], question["table_id"]
    records, rankings, tables = {}, {}, {}
    vector, passages, embedding_seconds = None, {}, 0.0
    anchors = []
    if "pinecone" in selected:
        vector, embedding_seconds = embedding.encode(text)
        passages = stores.search(tid, vector, passage_k)
        anchors = passage_order(text, vector, passages)[:passage_k]
    if "postgres" in selected:
        tables["postgres"] = stores.sql_retrieve(tid, text, row_k)
    if "neo4j" in selected:
        sql = tables.get("postgres", {})
        # A successful SQL operation has already selected/ranked the full table.
        seeds = (
            row_order(text, sql, anchors)[:row_k]
            if sql.get("selection_grounded", sql.get("ordered", False))
            else []
        )
        tables["neo4j"] = stores.graph_table(
            tid,
            anchors=anchors,
            question=text,
            seed_rows=seeds,
            limit=row_k,
            multihop=graph_policy != LEGACY_GRAPH_POLICY,
        )

    # The initial semantic search may miss a rare date or relation. Discover
    # linked passages from the complete returned row candidates BEFORE keeping
    # only row_k rows; then reverse-join the stronger passage anchors to rows.
    discovery = {"available": 0, "cap": 96, "truncated": False}
    discovery_missing = []
    initial_anchors = list(anchors)
    if "pinecone" in selected and tables:
        ids, discovery = candidate_links(text, tables, anchors)
        expanded = stores.passages(set(ids) - set(passages))
        passages.update(expanded["records"])
        discovery_missing = expanded["missing_ids"]
        anchors = passage_order(text, vector, passages)[:passage_k]

    row_choices, linked = {}, {}
    for store, table in tables.items():
        rows = table["rows"]
        order = row_order(text, table, anchors)
        row_choices[store] = order[:row_k]
        linked[store] = link_set(rows, row_choices[store])
        for row in rows:
            if row["row_index"] not in row_choices[store]:
                continue
            key = f"row:{tid}:{row['row_index']}"
            item = {
                "id": key,
                "kind": "row",
                "table_id": tid,
                "row_index": row["row_index"],
                "text": row["text"],
                "links": row["links"],
                "sources": [store],
            }
            if row.get("paths"):
                item["graph_paths"] = row["paths"]
            if key in records:
                if records[key]["text"] != item["text"]:
                    raise ValueError("Conflicting row text across selected stores")
                records[key]["sources"].append(store)
                if row.get("paths"):
                    records[key]["graph_paths"] = row["paths"]
            else:
                records[key] = item
        for item in table.get("aggregates", []):
            records[item["id"]] = item

    # Multi-hop graph evidence hangs off the selected neo4j rows only. Second-hop
    # passage IDs join neo4j's linked set (bodies come from Pinecone if selected);
    # the seed row always carries the hop with B's title, Neo4j's only text for B.
    hops, cross_ids = [], []
    if "neo4j" in tables:
        chosen = set(row_choices["neo4j"])
        hops = [
            hop
            for hop in tables["neo4j"].get("second_hop", [])
            if hop["seed_row_index"] in chosen
        ]
        for hop in hops:
            key = f"row:{tid}:{hop['seed_row_index']}"
            records[key].setdefault("graph_mentions", []).append(
                {
                    k: hop[k]
                    for k in ("via_passage_id", "passage_id", "title", "surface")
                }
            )
        if "pinecone" in selected:
            linked["neo4j"] = linked["neo4j"] | {hop["passage_id"] for hop in hops}
        for row in tables["neo4j"].get("cross_table_rows", []):
            paths = [p for p in row["paths"] if p["seed_row_index"] in chosen]
            if not paths:
                continue
            key = f"row:{row['table_id']}:{row['row_index']}"
            cross_ids.append(key)
            records[key] = {
                "id": key,
                "kind": "row",
                "table_id": row["table_id"],
                "table_title": row["table_title"],
                "row_index": row["row_index"],
                "text": row["text"],
                "links": row["links"],
                "sources": ["neo4j"],
                "graph_paths": paths,
            }

    missing = []
    if "pinecone" in selected:
        ids = set().union(*linked.values()) if linked else set()
        fetched = stores.passages(ids - set(passages) - set(discovery_missing))
        passages.update(fetched["records"])
        missing = sorted(set(discovery_missing) | set(fetched["missing_ids"]))
        semantic_order = passage_order(text, vector, passages)
        hop_paths = {}
        for hop in hops:
            hop_paths.setdefault(hop["passage_id"], []).append(hop)
        for pid, passage in passages.items():
            records[pid] = {
                "id": pid,
                "kind": "passage",
                "passage_id": pid,
                "title": passage["title"],
                "text": passage["text"],
                "sources": ["pinecone"],
            }
            if pid in hop_paths:
                # The body is Pinecone's; the path and its source table are Neo4j's.
                records[pid]["graph_paths"] = [
                    {
                        k: hop[k]
                        for k in (
                            "relation",
                            "seed_row_index",
                            "via_passage_id",
                            "passage_id",
                            "surface",
                        )
                    }
                    for hop in hop_paths[pid]
                ]
                records[pid]["source_table_id"] = hop_paths[pid][0]["source_table_id"]
        rankings["pinecone"] = semantic_order[:passage_k]
    else:
        semantic_order = []

    for store, table in tables.items():
        row_ids = [f"row:{tid}:{i}" for i in row_choices[store]]
        if store == "neo4j" and cross_ids:
            # Cross-table rows derive from seeds, like in-table neighbors: rank
            # them after the seed rows, alternating with the remaining rows.
            seeds = len(table.get("graph", {}).get("seed_rows", []))
            row_ids = row_ids[:seeds] + interleave(row_ids[seeds:], cross_ids)
        passage_ids = [pid for pid in semantic_order if pid in linked[store]][
            :passage_k
        ]
        rankings[store] = [
            item["id"] for item in table.get("aggregates", [])
        ] + interleave(row_ids, passage_ids)

    # Use a stable store order for both RRF tie-breaking and concatenation.
    rankings = {
        store: rankings[store]
        for store in ("postgres", "neo4j", "pinecone")
        if store in rankings
    }
    fusion_started = perf_counter()
    # Protect a balanced set of independent anchors and row-linked passages.
    # Repeated structural votes cannot consume the entire passage budget.
    row_groups = []
    for store, table in tables.items():
        by_id = {row["row_index"]: row for row in table["rows"]}
        row_groups.append([by_id[i] for i in row_choices[store]])
    if row_selection.RESERVATION_POLICY == row_selection.LEGACY_RESERVATION_POLICY:
        selected_rows = [row for group in row_groups for row in group]
        protected = reserve_passages(
            text, anchors, semantic_order, selected_rows, passage_k
        )
    else:
        # Only the top rows' linked passages are reserved; the remaining
        # passage slots follow the fused order across stores.
        protected = row_selection.reserve_linked_passages(
            text,
            semantic_order,
            row_groups,
            min(passage_k, row_selection.RESERVED_LINKED_CAP),
        )
    # Reserved linked passages may lie below a store's original top-k ranking.
    # Retain them at their real semantic rank for fusion, rather than inventing votes.
    if "pinecone" in rankings:
        rankings["pinecone"] = semantic_order
    items = fuse(
        rankings, records, row_k, passage_k, fusion, weights, protected=protected
    )
    fusion_seconds = perf_counter() - fusion_started
    return {
        "items": items,
        "candidate_records": records,
        "rankings": rankings,
        "semantic_anchors": anchors,
        "initial_search_anchors": initial_anchors,
        "passage_policy": PASSAGE_POLICY,
        "passage_ranking": "equal_lexical_semantic_rrf_k10",
        "passage_discovery": discovery,
        "candidate_passage_count": len(passages),
        "candidate_passage_text_bytes": sum(
            len(p["text"].encode("utf-8")) for p in passages.values()
        ),
        "protected_passages": protected,
        "reservation_policy": row_selection.RESERVATION_POLICY,
        "graph_policy": graph_policy,
        "graph_multihop": {
            "second_hop": hops,
            "cross_table_rows": cross_ids,
        }
        if "neo4j" in tables and graph_policy != LEGACY_GRAPH_POLICY
        else None,
        "row_selection": {
            store: {
                "selected_rows": row_choices[store],
                "candidate_rows": len(table["rows"]),
                "truncated": len(table["rows"]) > row_k,
            }
            for store, table in tables.items()
        },
        "candidate_evidence_sha256": object_hash(
            [records[key] for key in sorted(records)]
        ),
        "rankings_sha256": object_hash(rankings),
        "title": next(
            (table["title"] for table in tables.values() if table["title"]), ""
        ),
        "graph_covered": tables["neo4j"]["covered"] if "neo4j" in tables else None,
        "sql": tables.get("postgres", {}).get("sql"),
        "graph": tables.get("neo4j", {}).get("graph"),
        "missing_passage_ids": missing,
        "empty_stores": [store for store, ranking in rankings.items() if not ranking],
        "seconds": perf_counter() - started,
        "embedding_seconds": embedding_seconds,
        "fusion": fusion,
        "fusion_seconds": fusion_seconds,
        "fusion_weights": weights if fusion == "weighted_rrf" else None,
        "limitations": ["pinecone_table_membership_capped"]
        if "pinecone" in selected
        else [],
    }
