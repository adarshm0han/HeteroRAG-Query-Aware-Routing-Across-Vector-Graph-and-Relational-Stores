"""Offline routing-policy simulator over published routing/fusion outcomes.

Standard library only. Reads ``results/heterorag/outcomes.csv`` and replays
policies over the ``routing_fusion`` phase, where every condition answered the
same questions. Nothing is re-run; each simulated policy only picks among
recorded outcomes.

The oracle uses hindsight (it looks at F1) and is an upper bound, not a policy.
The cascade policies decide escalation from answer-independent signals only.
"""

import argparse
import csv
import json
import random
import re
import sys
from collections import defaultdict
from pathlib import Path

DEFAULT_CSV = Path("results/heterorag/outcomes.csv")
PHASE = "routing_fusion"
BASELINE = "fixed_postgres_pinecone"
OPTIONS = (
    "postgres",
    "neo4j",
    "pinecone",
    "postgres_neo4j",
    "postgres_pinecone",
    "neo4j_pinecone",
    "all",
)
DRAWS = 2000
SEED = 20261116
CUE_RE = re.compile(r"\b(same|also|both|other|another)\b", re.IGNORECASE)
# Fields an escalation rule may read. F1, EM, prediction and reference are excluded.
ESCALATION_FIELDS = frozenset(
    {"status", "abstained", "empty_evidence", "graph_covered_snapshot", "question"}
)


def _flag(value):
    return str(value).strip().lower() in ("1", "1.0", "true", "yes")


def _num(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def load(csv_path=DEFAULT_CSV):
    """Return {condition: {question_id: row}} for the routing_fusion phase."""
    by_condition = defaultdict(dict)
    with open(csv_path, newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row.get("phase") != PHASE:
                continue
            by_condition[row["condition"]][row["question_id"]] = row
    return by_condition


def outcome(row):
    """Score fields of one recorded outcome; failures count as zero."""
    failed = row.get("status") == "failed"
    return {
        "em": 0.0 if failed else _num(row.get("em")),
        "f1": 0.0 if failed else _num(row.get("f1")),
        "requests": _num(row.get("data_requests")),
    }


def weak_signal(row):
    """True when the first pass shows an answer-independent failure signal."""
    return (
        _flag(row["abstained"])
        or _flag(row["empty_evidence"])
        or row["status"] in ("failed", "empty_evidence")
    )


def should_escalate(row, use_cues=False):
    """Escalation rule. Reads only ESCALATION_FIELDS, never F1/EM/reference."""
    if not weak_signal(row):
        return False
    if _flag(row["graph_covered_snapshot"]):
        return True
    return bool(use_cues and CUE_RE.search(row["question"] or ""))


def fixed_policy(data, condition, qids):
    return {q: outcome(data[condition][q]) for q in qids}


def oracle_policy(data, qids):
    """Hindsight upper bound over the seven fixed subsets."""
    result, chosen = {}, {}
    for q in qids:
        best = None
        for rank, option in enumerate(OPTIONS):
            o = outcome(data["fixed_" + option][q])
            key = (-o["f1"], o["requests"], rank)
            if best is None or key < best[0]:
                best = (key, o, option)
        result[q], chosen[q] = best[1], best[2]
    return result, chosen


def cascade_policy(data, qids, use_cues=False):
    first, second = data["fixed_postgres_pinecone"], data["fixed_all"]
    result, escalated = {}, 0
    for q in qids:
        pass1 = outcome(first[q])
        if should_escalate(first[q], use_cues=use_cues):
            pass2 = outcome(second[q])
            escalated += 1
            result[q] = {
                "em": pass2["em"],
                "f1": pass2["f1"],
                "requests": pass1["requests"] + pass2["requests"],
            }
        else:
            result[q] = pass1
    return result, escalated


def _percentile(sorted_values, pct):
    """Linear interpolation, matching numpy.percentile's default method."""
    position = (len(sorted_values) - 1) * pct / 100.0
    low = int(position)
    high = min(low + 1, len(sorted_values) - 1)
    return sorted_values[low] + (sorted_values[high] - sorted_values[low]) * (position - low)


def cluster_interval(values, tables, draws=DRAWS, seed=SEED):
    """Stdlib port of baseline.report.cluster_interval (table-clustered percentile
    bootstrap of a ratio of sums). Same seed and logic; the RNG stream differs from
    numpy's, so bounds are close to but not bit-identical with published ones."""
    if not values:
        return [None, None]
    groups = defaultdict(list)
    for value, table in zip(values, tables):
        groups[table].append(value)
    sums = [sum(v) for v in groups.values()]
    counts = [len(v) for v in groups.values()]
    rng = random.Random(seed)
    k = len(sums)
    samples = []
    for _ in range(draws):
        chosen = [rng.randrange(k) for _ in range(k)]
        samples.append(sum(sums[i] for i in chosen) / sum(counts[i] for i in chosen))
    samples.sort()
    return [_percentile(samples, 2.5), _percentile(samples, 97.5)]


def summarize(name, result, baseline, qids, tables, note="", draws=DRAWS):
    n = len(qids)
    deltas = [result[q]["f1"] - baseline[q]["f1"] for q in qids]
    return {
        "policy": name,
        "n": n,
        "em": sum(result[q]["em"] for q in qids) / n,
        "f1": sum(result[q]["f1"] for q in qids) / n,
        "data_requests": sum(result[q]["requests"] for q in qids) / n,
        "f1_delta_vs_pgpc": sum(deltas) / n,
        "f1_delta_ci95": cluster_interval(deltas, [tables[q] for q in qids], draws=draws),
        "note": note,
    }


def simulate(csv_path=DEFAULT_CSV, draws=DRAWS):
    data = load(csv_path)
    qids = sorted(data[BASELINE])
    tables = {q: data[BASELINE][q]["table_id"] for q in qids}
    baseline = fixed_policy(data, BASELINE, qids)
    oracle, _ = oracle_policy(data, qids)
    cascade, esc = cascade_policy(data, qids)
    cascade_cue, esc_cue = cascade_policy(data, qids, use_cues=True)
    rows = [
        ("fixed_postgres_pinecone", baseline, "recorded"),
        ("fixed_all", fixed_policy(data, "fixed_all", qids), "recorded"),
        ("routed_rrf", fixed_policy(data, "routed_rrf", qids), "recorded"),
        ("cascade", cascade, f"escalated {esc}/{len(qids)}"),
        ("cascade_cues", cascade_cue, f"escalated {esc_cue}/{len(qids)}"),
        ("oracle", oracle, "UPPER BOUND (hindsight on F1)"),
    ]
    return [summarize(n, r, baseline, qids, tables, note, draws) for n, r, note in rows]


def format_table(rows):
    lines = [
        f"{'policy':<24}{'EM':>7}{'F1':>7}{'reqs':>7}{'dF1':>8}  {'95% CI (table bootstrap)':<24}  note"
    ]
    for r in rows:
        lo, hi = r["f1_delta_ci95"]
        ci = "n/a" if lo is None else f"[{lo:+.3f}, {hi:+.3f}]"
        lines.append(
            f"{r['policy']:<24}{r['em']:>7.3f}{r['f1']:>7.3f}{r['data_requests']:>7.2f}"
            f"{r['f1_delta_vs_pgpc']:>+8.3f}  {ci:<24}  {r['note']}"
        )
    lines.append(
        "dF1 = paired F1 delta vs fixed_postgres_pinecone. Oracle picks the best fixed "
        "subset per question using hindsight; it is not deployable."
    )
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--csv", type=Path, default=DEFAULT_CSV)
    parser.add_argument("--json", action="store_true", help="emit JSON instead of a table")
    args = parser.parse_args(argv)
    rows = simulate(args.csv)
    if args.json:
        json.dump(rows, sys.stdout, indent=2)
        sys.stdout.write("\n")
    else:
        print(format_table(rows))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
