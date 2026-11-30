import csv

import pytest

from tools import simulate_routing as sim

FIELDS = [
    "phase", "condition", "question_id", "table_id", "question", "reference",
    "prediction", "em", "f1", "status", "abstained", "empty_evidence",
    "graph_covered_snapshot", "data_requests",
]
CONDITIONS = ["fixed_" + o for o in sim.OPTIONS] + ["routed_rrf"]


def _row(condition, qid, **kw):
    row = {
        "phase": "routing_fusion", "condition": condition, "question_id": qid,
        "table_id": "t" + qid, "question": "Who won, the plain one?", "reference": "x",
        "prediction": "y", "em": "0.0", "f1": "0.0", "status": "completed",
        "abstained": "0", "empty_evidence": "0", "graph_covered_snapshot": "False",
        "data_requests": "1",
    }
    row.update(kw)
    return row


@pytest.fixture
def csv_path(tmp_path):
    rows = {(c, q): _row(c, q) for c in CONDITIONS for q in ("q1", "q2", "q3", "q4")}
    # q1: neo4j and postgres_pinecone tie on F1; neo4j is cheaper -> neo4j.
    rows["fixed_neo4j", "q1"].update(f1="0.8", data_requests="1")
    rows["fixed_postgres_pinecone", "q1"].update(f1="0.8", data_requests="3")
    # q2: postgres and pinecone tie on F1 and cost -> OPTIONS order picks postgres.
    rows["fixed_postgres", "q2"].update(f1="0.5", data_requests="2")
    rows["fixed_pinecone", "q2"].update(f1="0.5", data_requests="2")
    # q3: pass1 abstains and graph is covered -> escalate.
    rows["fixed_postgres_pinecone", "q3"].update(abstained="1", graph_covered_snapshot="True", data_requests="2")
    rows["fixed_all", "q3"].update(f1="1.0", em="1.0", data_requests="4")
    # q4: pass1 abstains, no graph coverage, cue word -> escalates only with cues.
    rows["fixed_postgres_pinecone", "q4"].update(abstained="1", data_requests="2", question="Which team also won?")
    rows["fixed_all", "q4"].update(f1="1.0", data_requests="5")
    # A link_access row must be ignored.
    extra = _row("fixed_all", "q1", phase="link_access", f1="1.0")
    path = tmp_path / "outcomes.csv"
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(list(rows.values()) + [extra])
    return path


def test_oracle_tie_break(csv_path):
    data = sim.load(csv_path)
    result, chosen = sim.oracle_policy(data, ["q1", "q2", "q3"])
    assert chosen["q1"] == "neo4j" and result["q1"]["requests"] == 1
    assert chosen["q2"] == "postgres"
    assert chosen["q3"] == "all"  # only fixed_all scores on q3


def test_cascade_cost_accounting(csv_path):
    data = sim.load(csv_path)
    qids = ["q1", "q2", "q3", "q4"]
    plain, escalated = sim.cascade_policy(data, qids)
    assert escalated == 1
    assert plain["q3"] == {"em": 1.0, "f1": 1.0, "requests": 6.0}
    assert plain["q4"]["requests"] == 2.0 and plain["q4"]["f1"] == 0.0
    assert plain["q1"] == {"em": 0.0, "f1": 0.8, "requests": 3.0}
    cued, escalated = sim.cascade_policy(data, qids, use_cues=True)
    assert escalated == 2
    assert cued["q4"] == {"em": 0.0, "f1": 1.0, "requests": 7.0}


class _Guarded(dict):
    def __getitem__(self, key):
        if key not in sim.ESCALATION_FIELDS:
            raise AssertionError(f"escalation read forbidden field {key!r}")
        return super().__getitem__(key)

    def get(self, key, default=None):
        return self[key] if key in self else default


@pytest.mark.parametrize("use_cues", [False, True])
def test_escalation_never_reads_scores(use_cues):
    for overrides in ({}, {"abstained": "1"}, {"status": "failed"}, {"empty_evidence": "1",
                      "graph_covered_snapshot": "True"}, {"abstained": "1", "question": "both?"}):
        base = _row("fixed_postgres_pinecone", "q", **overrides)
        row = _Guarded(base)
        sim.should_escalate(row, use_cues=use_cues)
        # Changing scores and reference must not change the decision.
        flipped = _Guarded({**base, "f1": "1.0", "em": "1.0", "reference": "zzz"})
        assert sim.should_escalate(flipped, use_cues) == sim.should_escalate(row, use_cues)


def test_failures_score_zero_and_cli_runs(csv_path, capsys):
    assert sim.outcome({"status": "failed", "f1": "0.9", "em": "1.0", "data_requests": "2"})["f1"] == 0.0
    rows = sim.simulate(csv_path, draws=50)
    names = [r["policy"] for r in rows]
    assert names[0] == "fixed_postgres_pinecone" and "oracle" in names
    assert rows[0]["f1_delta_vs_pgpc"] == 0.0
    assert sim.main(["--csv", str(csv_path), "--json"]) == 0
    assert "UPPER BOUND" in capsys.readouterr().out
