import pytest

from routing.fusion import fuse
from routing.row_selection import (
    RESERVED_LINKED_CAP,
    reserve_linked_passages,
    reserve_passages,
)


def test_rrf_deduplicates_each_source_and_respects_evidence_type_limits():
    records = {
        "a": {"id": "a", "kind": "row"},
        "b": {"id": "b", "kind": "row"},
        "p": {"id": "p", "kind": "passage"},
    }
    result = fuse(
        {"postgres": ["a", "a", "b"], "neo4j": ["b", "a"], "pinecone": ["p"]},
        records,
        row_k=1,
        passage_k=1,
    )
    assert [item["id"] for item in result] == ["a", "p"]
    assert result[0]["ranked_by"] == ["postgres", "neo4j"]


def test_concat_preserves_source_order_and_deduplicates():
    records = {key: {"id": key, "kind": "row"} for key in "abc"}
    result = fuse({"postgres": ["b", "a"], "neo4j": ["a", "c"]}, records, mode="concat")
    assert [item["id"] for item in result] == ["b", "a", "c"]


def test_weighted_rrf_changes_order_without_changing_candidate_set():
    records = {key: {"id": key, "kind": "row"} for key in "ab"}
    rankings = {"postgres": ["a", "b"], "neo4j": ["b", "a"]}
    unweighted = fuse(rankings, records)
    weighted = fuse(
        rankings, records, mode="weighted_rrf", weights={"postgres": 0.1, "neo4j": 0.9}
    )
    assert [item["id"] for item in unweighted] == ["a", "b"]
    assert [item["id"] for item in weighted] == ["b", "a"]
    with pytest.raises(ValueError, match="positive weights"):
        fuse(rankings, records, mode="weighted_rrf", weights={"postgres": 1.0})


def _two_store_case():
    rows = {f"r{i}": {"id": f"r{i}", "kind": "row"} for i in range(2)}
    passages = {
        key: {"id": key, "kind": "passage"}
        for key in ["L0", "L1", "L2", "L3", "S0", "S1", "S2", "S3"]
    }
    rankings = {
        "postgres": ["r0", "L0", "r1", "L1", "L2", "L3"],
        "pinecone": ["S0", "S1", "S2", "L3", "S3"],
    }
    return rankings, {**rows, **passages}


def test_fusion_modes_now_choose_different_passages_around_a_small_reservation():
    rankings, records = _two_store_case()
    weights = {"postgres": 0.01, "pinecone": 0.99}

    def passages(mode):
        result = fuse(
            rankings,
            records,
            row_k=2,
            passage_k=3,
            mode=mode,
            weights=weights,
            protected=["L0"],
        )
        return [item["id"] for item in result if item["kind"] == "passage"]

    concat = passages("concat")
    plain = passages("rrf")
    weighted = passages("weighted_rrf")
    assert concat == ["L0", "L1", "L2"]
    assert plain == ["L3", "S0", "L0"]
    assert weighted == ["S0", "S1", "L0"]
    assert len({tuple(concat), tuple(plain), tuple(weighted)}) == 3
    assert len({frozenset(concat), frozenset(plain), frozenset(weighted)}) == 3


def test_fused_items_keep_their_score_and_rank():
    rankings, records = _two_store_case()
    rrf_items = {item["id"]: item for item in fuse(rankings, records)}
    assert rrf_items["L3"]["fusion_score"] == pytest.approx(1 / 66 + 1 / 64)
    assert rrf_items["L3"]["fusion_rank"] == 1
    weighted = fuse(
        rankings,
        records,
        mode="weighted_rrf",
        weights={"postgres": 0.01, "pinecone": 0.99},
    )
    assert weighted[0]["id"] == "S0"
    assert weighted[0]["fusion_score"] == pytest.approx(0.99 / 61)
    concat = fuse(rankings, records, mode="concat")
    assert all(item["fusion_score"] is None for item in concat)
    assert [item["fusion_rank"] for item in concat] == sorted(
        item["fusion_rank"] for item in concat
    )


def test_linked_passages_of_top_rows_are_reserved_and_always_kept():
    noise = [f"/wiki/Noise{i}" for i in range(20)]
    semantic = noise + ["/wiki/B", "/wiki/A", "/wiki/C", "/wiki/D"]
    postgres_rows = [
        {"row_index": 5, "text": "Name: X", "passage_ids": ["/wiki/A", "/wiki/B"]},
        {"row_index": 7, "text": "Name: Y", "passage_ids": ["/wiki/D"]},
    ]
    neo4j_rows = [
        {"row_index": 9, "text": "Name: Z", "passage_ids": ["/wiki/C"]},
        postgres_rows[0],
    ]
    reserved = reserve_linked_passages(
        "Which one?", semantic, [postgres_rows, neo4j_rows], limit=2
    )
    # Rank-by-rank across stores: row 5's best link, then row 9's.
    assert reserved == ["/wiki/B", "/wiki/C"]
    assert RESERVED_LINKED_CAP == 4
    full = reserve_linked_passages("Which one?", semantic, [postgres_rows, neo4j_rows])
    assert full == ["/wiki/B", "/wiki/C", "/wiki/D", "/wiki/A"]
    # Unlike the legacy policy, the reservation is not padded with noise.
    legacy = reserve_passages(
        "Which one?", noise[:12], semantic, postgres_rows + neo4j_rows, 12
    )
    assert len(legacy) == 12 and "/wiki/Noise0" in legacy
    assert "/wiki/Noise0" not in reserved

    records = {pid: {"id": pid, "kind": "passage"} for pid in semantic}
    rankings = {"postgres": noise, "pinecone": semantic}
    for mode in ("rrf", "weighted_rrf", "concat"):
        result = fuse(
            rankings,
            records,
            passage_k=4,
            mode=mode,
            weights={"postgres": 0.5, "pinecone": 0.5},
            protected=reserved,
        )
        kept = [item["id"] for item in result]
        assert set(reserved) <= set(kept) and len(kept) == 4
