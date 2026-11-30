"""Adaptive cascade: postgres_pinecone first, escalate to all stores on weak evidence.

The escalation decision uses only signals pass 1 already produced; no paid call.
"""

import re

FIRST = "postgres_pinecone"
ESCALATION = "all"
# Any one strong reason escalates; weak reasons escalate only together.
STRONG = frozenset(
    {
        "reader_abstained",
        "verdict_insufficient",
        "all_attempts_rejected",
        "missing_passages",
        "empty_stores",
    }
)
MIN_WEAK_REASONS = 2
LARGE_TABLE_ROWS = 20
TOP_PACKED_ROWS = 3
CUE_WORDS = re.compile(r"\b(same|also|both|other|another)\b", re.IGNORECASE)


class CascadeRouter:
    """Fixed first pass; the pipeline decides on escalation after reading."""

    is_replay = False

    def choose(self, question, graph_available=None, table_metadata=None):
        return {
            "option": FIRST,
            "method": "cascade",
            "escalation_option": ESCALATION,
            "seconds": 0.0,
            "api_requests": 0,
        }


def _unlinked_top_rows(packed):
    passages = {item["source_id"] for item in packed if item["kind"] == "passage"}
    rows = [item for item in packed if item["kind"] == "row"][:TOP_PACKED_ROWS]
    return bool(rows) and not any(
        link.get("passage_id") in passages
        for row in rows
        for link in row.get("links", [])
    )


def escalation(question, retrieval, answer, graph_available=None, metadata=None):
    """Pure: pass-1 signals -> {escalate, reasons, graph_eligible}."""
    check = answer.get("answer_check") or {}
    attempts = check.get("attempts") or []
    sql = retrieval.get("sql")
    rows = (metadata or {}).get("row_count")
    signals = {
        "reader_abstained": bool(answer.get("abstain")),
        "verdict_insufficient": check.get("verdict") == "insufficient",
        "all_attempts_rejected": bool(attempts)
        and all(a.get("status") == "rejected" for a in attempts),
        "missing_passages": bool(retrieval.get("missing_passage_ids")),
        "empty_stores": bool(retrieval.get("empty_stores")),
        "rows_truncated": any(
            s.get("truncated") for s in retrieval.get("row_selection", {}).values()
        ),
        "sql_not_grounded": sql is not None and sql.get("status") != "executed",
        "top_rows_unlinked": _unlinked_top_rows(retrieval.get("evidence", [])),
        "cue_words": bool(CUE_WORDS.search(question)),
        "large_table": rows is not None and rows > LARGE_TABLE_ROWS,
    }
    reasons = [name for name, hit in signals.items() if hit]
    graph_eligible = (
        graph_available is True or retrieval.get("graph_covered") is True
    )
    weak = [r for r in reasons if r not in STRONG]
    return {
        "escalate": graph_eligible
        and (any(r in STRONG for r in reasons) or len(weak) >= MIN_WEAK_REASONS),
        "reasons": reasons,
        "graph_eligible": graph_eligible,
    }


def data_requests(events):
    return sum(1 for event in events if event.get("kind", "data") == "data")
