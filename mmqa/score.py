"""Score the MMQA runs: EM/F1 per condition, per question type, and paired table-clustered bootstrap CIs.

Reads mmqa/runs/<condition>-part*/results/*.json and writes mmqa/results/scores.json
(one row per question and condition) and mmqa/results/summary.json.
"""
import glob
import json
import random
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from baseline.common import answer_scores  # noqa: E402

CONDITIONS = {
    "newgraph": "All stores, new graph (multihop_mentions_cross_table_v1)",
    "oldgraph": "All stores, old graph (table_bounded_v1)",
    "pgpc": "PostgreSQL + Pinecone",
}
PAIRS = [("newgraph", "oldgraph"), ("newgraph", "pgpc"), ("oldgraph", "pgpc")]
DRAWS, SEED = 2000, 0


def load(condition, refs):
    rows = {}
    for f in sorted(glob.glob(str(HERE / "runs" / f"{condition}-*" / "results" / "*.json"))):
        r = json.load(open(f))
        if r.get("status") not in ("completed", "empty_evidence"):
            continue
        q = r["question"]
        answer = "" if r["answer"].get("abstain") else r["answer"].get("answer", "")
        ref = refs[q["question_id"]]
        rows[q["question_id"]] = {
            "question_id": q["question_id"], "table_id": q["table_id"], "type": ref["type"],
            "condition": condition, "gold": ref["answer"], "prediction": answer,
            **answer_scores(ref["answer"], answer), "seconds": r["total_seconds"],
        }
    return rows


def pct(values):
    return round(100 * sum(values) / len(values), 1) if values else None


def bootstrap(a, b, ids):
    tables = {}
    for i in ids:
        tables.setdefault(a[i]["table_id"], []).append(i)
    keys, rng, draws = list(tables), random.Random(SEED), []
    for _ in range(DRAWS):
        sample = [i for t in rng.choices(keys, k=len(keys)) for i in tables[t]]
        draws.append(100 * statistics.mean(a[i]["f1"] - b[i]["f1"] for i in sample))
    draws.sort()
    diff = [a[i]["f1"] - b[i]["f1"] for i in ids]
    return {
        "n": len(ids), "f1_diff": round(100 * statistics.mean(diff), 2),
        "ci95": [round(draws[int(0.025 * DRAWS)], 2), round(draws[int(0.975 * DRAWS) - 1], 2)],
        "better": sum(d > 0 for d in diff), "worse": sum(d < 0 for d in diff),
    }


def main():
    refs = json.load(open(HERE / "data" / "references.json"))
    runs = {c: load(c, refs) for c in CONDITIONS}
    summary = {"conditions": {}, "pairs": {}}
    for c, rows in runs.items():
        vals = list(rows.values())
        types = {}
        for r in vals:
            types.setdefault(r["type"], []).append(r)
        summary["conditions"][c] = {
            "label": CONDITIONS[c], "n": len(vals),
            "em": pct([r["em"] for r in vals]), "f1": pct([r["f1"] for r in vals]),
            "median_seconds": round(statistics.median(r["seconds"] for r in vals), 1) if vals else None,
            "by_type": {t: {"n": len(rs), "em": pct([r["em"] for r in rs]), "f1": pct([r["f1"] for r in rs])}
                        for t, rs in sorted(types.items())},
        }
    for a, b in PAIRS:
        ids = sorted(set(runs[a]) & set(runs[b]))
        if ids:
            summary["pairs"][f"{a}_vs_{b}"] = bootstrap(runs[a], runs[b], ids)
    out = HERE / "results"
    out.mkdir(exist_ok=True)
    rows = [r for c in runs for r in runs[c].values()]
    (out / "scores.json").write_text(json.dumps(rows, indent=1))
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
