"""Adaptive cascade: pure escalation rule and two-pass pipeline contract, offline."""

import pytest

from routing import cascade
from routing.cascade import CascadeRouter, escalation
from routing.cli import arguments
from routing.options import OPTIONS
from routing.pipeline import Pipeline

from .fixtures import QUESTION, FakeEmbedding, FakeReader, FakeStores, FakeTokenizer

CLEAN = {
    "missing_passage_ids": [],
    "empty_stores": [],
    "row_selection": {"postgres": {"truncated": False}},
    "sql": {"status": "executed"},
    "evidence": [
        {
            "source_id": "row:t:0",
            "kind": "row",
            "links": [{"passage_id": "/wiki/Ada"}],
        },
        {"source_id": "/wiki/Ada", "kind": "passage"},
    ],
}
ANSWERED = {"answer": "Rocket", "abstain": False}


def test_clean_first_pass_does_not_escalate():
    check = escalation("Who scored most?", CLEAN, ANSWERED, True)
    assert check == {"escalate": False, "reasons": [], "graph_eligible": True}


@pytest.mark.parametrize(
    "retrieval, answer, reason",
    [
        (CLEAN, {"abstain": True}, "reader_abstained"),
        (CLEAN, {"answer_check": {"verdict": "insufficient"}}, "verdict_insufficient"),
        (
            CLEAN,
            {"answer_check": {"attempts": [{"status": "rejected"}] * 2}},
            "all_attempts_rejected",
        ),
        ({**CLEAN, "missing_passage_ids": ["/wiki/X"]}, ANSWERED, "missing_passages"),
        ({**CLEAN, "empty_stores": ["pinecone"]}, ANSWERED, "empty_stores"),
    ],
)
def test_any_strong_signal_escalates(retrieval, answer, reason):
    check = escalation("Who scored most?", retrieval, answer, True)
    assert check["escalate"] and reason in check["reasons"]


def test_weak_signals_need_company():
    one = escalation("Who also played?", CLEAN, ANSWERED, True)
    assert one["reasons"] == ["cue_words"] and not one["escalate"]
    big = {"row_count": cascade.LARGE_TABLE_ROWS + 1}
    two = escalation("Who also played?", CLEAN, ANSWERED, True, big)
    assert two["reasons"] == ["cue_words", "large_table"] and two["escalate"]


def test_weak_retrieval_signals_are_detected():
    retrieval = {
        **CLEAN,
        "row_selection": {"postgres": {"truncated": True}},
        "sql": {"status": "lexical_fallback"},
        "evidence": [{"source_id": "row:t:0", "kind": "row", "links": []}],
    }
    check = escalation("Who scored most?", retrieval, ANSWERED, True)
    assert check["reasons"] == [
        "rows_truncated",
        "sql_not_grounded",
        "top_rows_unlinked",
    ]


@pytest.mark.parametrize("available", [False, None])
def test_never_escalates_without_a_known_graph(available):
    check = escalation("Who scored most?", CLEAN, {"abstain": True}, available)
    assert not check["escalate"] and not check["graph_eligible"]
    assert "reader_abstained" in check["reasons"]


def test_options_keep_seven_fixed_subsets():
    assert len(OPTIONS) == 7 and "cascade" not in OPTIONS


def test_cli_registers_cascade_and_requires_graph_coverage(tmp_path):
    base = ["--questions", "q.json", "--output", str(tmp_path / "run")]
    with pytest.raises(SystemExit):
        arguments([*base, "--option", "cascade"])
    args = arguments([*base, "--option", "cascade", "--graph-catalog", "g.json"])
    assert args.option == "cascade"


class AbstainOnceReader(FakeReader):
    """Abstains on the first read only, to force one escalation."""

    def generate(self, context, evidence):
        answer = super().generate(context, evidence)
        if self.calls == 1:
            return {**answer, "answer": "", "citations": [], "abstain": True}
        return answer


def pipeline(reader):
    instances = []

    def factory(allowed):
        instances.append(FakeStores(allowed))
        return instances[-1]

    app = Pipeline(CascadeRouter(), factory, FakeEmbedding(), reader, FakeTokenizer())
    return app, instances


def test_cascade_without_escalation_runs_one_pass_and_no_decisions():
    app, instances = pipeline(FakeReader())
    result = app.run(QUESTION, graph_available=True)
    assert result["status"] == "completed" and result["answer"]["answer"] == "Rocket"
    assert result["decisions_calls"] == [] and result["decision"]["api_requests"] == 0
    assert result["selected_stores"] == list(OPTIONS["postgres_pinecone"])
    assert len(instances) == 1 and instances[0].closed
    assert {e["store"] for e in result["database_calls"]} == {"postgres", "pinecone"}
    assert not result["cascade"]["escalation"]["escalate"]
    assert result["cascade"]["final_pass"] == 1
    (first,) = result["cascade"]["passes"]
    assert first["data_requests"] == len(result["database_calls"])


def test_cascade_escalates_to_all_stores_and_keeps_both_passes():
    app, instances = pipeline(AbstainOnceReader())
    result = app.run(QUESTION, graph_available=True)
    assert result["status"] == "completed"
    assert "reader_abstained" in result["cascade"]["escalation"]["reasons"]
    first, second = result["cascade"]["passes"]
    assert first["selected_stores"] == list(OPTIONS["postgres_pinecone"])
    assert second["selected_stores"] == list(OPTIONS["all"])
    assert first["answer"]["abstain"] and not second["answer"]["abstain"]
    assert result["answer"]["answer"] == "Rocket"
    assert result["cascade"]["final_pass"] == 2
    assert result["selected_stores"] == list(OPTIONS["all"])
    assert result["decision"]["option"] == "all"
    assert result["decision"]["initial_option"] == "postgres_pinecone"
    assert [s.allowed for s in instances] == [
        frozenset(OPTIONS["postgres_pinecone"]),
        frozenset(OPTIONS["all"]),
    ]
    assert all(s.closed for s in instances)
    assert "neo4j" not in {e["store"] for e in instances[0].events}
    assert first["data_requests"] + second["data_requests"] == len(
        result["database_calls"]
    )
    assert app.reader.calls == 2


def test_cascade_keeps_first_answer_when_second_pass_abstains(monkeypatch):
    class AbstainAfterFirst(FakeReader):
        def generate(self, context, evidence):
            answer = super().generate(context, evidence)
            if self.calls > 1:
                return {**answer, "answer": "", "citations": [], "abstain": True}
            return answer

    monkeypatch.setattr(
        "routing.pipeline.escalation",
        lambda *args: {"escalate": True, "reasons": ["forced"], "graph_eligible": True},
    )
    app, instances = pipeline(AbstainAfterFirst())
    result = app.run(QUESTION, graph_available=True)
    first, second = result["cascade"]["passes"]
    assert second["answer"]["abstain"] and result["cascade"]["final_pass"] == 1
    assert result["answer"] == first["answer"]
    assert result["answer"]["answer"] == "Rocket"
    assert result["selected_stores"] == list(OPTIONS["postgres_pinecone"])
    assert result["decision"]["option"] == "postgres_pinecone"
    assert len(instances) == 2 and all(s.closed for s in instances)
    assert len(result["database_calls"]) == sum(len(s.events) for s in instances)
