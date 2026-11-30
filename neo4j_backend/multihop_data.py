"""Offline data builder for multi-hop graph facts (no database writes).

The current Neo4j graph only duplicates PostgreSQL's row -> passage links.
This module derives facts the other stores lack, entirely offline from the
WikiTables-WithLinks corpus archive:

* ``tables.txt``          the evaluation table ids that must be ingested
* ``mentions.jsonl``      Passage -[MENTIONS]-> Passage edges (title matches)
* ``neighbor_rows.jsonl`` rows in other corpus tables linking the same page
* ``stats.json``          size estimates against Aura Free limits
* ``natural_two_hop.json``honest count of HybridQA answers that need a 2nd hop
* ``probe_questions.json`` / ``probe_references.json`` / ``probe_report.md``
  a CONSTRUCTED (synthetic) two-hop probe set generated with a local model

Usage::

    .venv/bin/python -m neo4j_backend.multihop_data build
    .venv/bin/python -m neo4j_backend.multihop_data natural
    .venv/bin/python -m neo4j_backend.multihop_data probe --max-items 100
    .venv/bin/python -m neo4j_backend.multihop_data all
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import re
import sys
import time
import urllib.request
import zipfile
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import unquote

REPO = Path(__file__).resolve().parents[1]
CORPUS_ZIP = REPO / "postgres/data/corpus.zip"
QUESTIONS_DIR = REPO / "postgres/data/questions"
OUTCOMES_CSV = REPO / "results/heterorag/outcomes.csv"
LIVE_EVAL_QUESTIONS = REPO / "artifacts/live-eval/questions.json"
GRAPH_TABLE_IDS = REPO / "experiments/heterorag/routing-fusion/graph-table-ids.json"
OUT_DIR = REPO / "artifacts/graph-multihop"

AURA_FREE_NODES = 200_000
AURA_FREE_RELATIONSHIPS = 400_000

MAX_TITLE_TOKENS = 8
MIN_TITLE_CHARS = 4
COMMON_WORD_MIN_LOWER_COUNT = 50
HUB_MAX_TABLES = 20
NEIGHBOR_CAP_PER_PAGE = 5

OLLAMA_URL = "http://localhost:11434/api/chat"
OLLAMA_MODEL = "qwen3.5:4b"

TOKEN_RE = re.compile(r"\w+|[^\w\s]")
DISAMBIG_RE = re.compile(r"\s*\([^()]*\)\s*$")
STOPWORDS = frozenset(
    "a an and are as at be by for from has he her his in is it its of on or "
    "she that the their they this to was were which who with".split()
)
# Calendar names are linked everywhere and carry no entity information.
CALENDAR_WORDS = frozenset(
    "january february march april may june july august september october "
    "november december monday tuesday wednesday thursday friday saturday sunday".split()
)


# --------------------------------------------------------------------------
# Corpus loading
# --------------------------------------------------------------------------


@dataclass
class Table:
    table_id: str
    title: str
    headers: list[str]
    data: list  # list of rows; each row is a list of [cell_text, [page_ids]]

    def row_text(self, row_index: int) -> str:
        cells = self.data[row_index]
        return " | ".join(
            f"{self.headers[c]}: {cell[0]}" for c, cell in enumerate(cells)
        )

    def row_links(self, row_index: int) -> list[dict]:
        out = []
        for c, (cell_text, pages) in enumerate(self.data[row_index]):
            for page_id in pages:
                out.append(
                    {"page_id": page_id, "column": self.headers[c],
                     "cell_text": str(cell_text)}
                )
        return out

    def linked_pages(self) -> set[str]:
        return {p for row in self.data for _, pages in row for p in pages}

    def cell_texts(self) -> list[str]:
        texts = [h for h in self.headers]
        texts.extend(str(cell[0]) for row in self.data for cell in row)
        return texts


@dataclass
class Corpus:
    tables: dict[str, Table] = field(default_factory=dict)
    passages: dict[str, str] = field(default_factory=dict)


def load_corpus(zip_path: Path = CORPUS_ZIP) -> Corpus:
    corpus = Corpus()
    with zipfile.ZipFile(zip_path) as zf:
        for info in zf.infolist():
            name = info.filename
            if not name.endswith(".json"):
                continue
            if "/tables_tok/" in name:
                raw = json.loads(zf.read(info))
                table_id = name.rsplit("/", 1)[-1][: -len(".json")]
                corpus.tables[table_id] = Table(
                    table_id=table_id,
                    title=str(raw.get("title", "")),
                    headers=[str(h[0]) for h in raw["header"]],
                    data=raw["data"],
                )
            elif "/request_tok/" in name:
                for page_id, text in json.loads(zf.read(info)).items():
                    if text and page_id not in corpus.passages:
                        corpus.passages[page_id] = text
    return corpus


# --------------------------------------------------------------------------
# Title matching
# --------------------------------------------------------------------------


def tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall(text)


def tokenize_spans(text: str) -> list[tuple[str, int, int]]:
    return [(m.group(), m.start(), m.end()) for m in TOKEN_RE.finditer(text)]


def page_title(page_id: str) -> str:
    name = page_id[len("/wiki/"):] if page_id.startswith("/wiki/") else page_id
    return unquote(name).replace("_", " ").strip()


def strip_disambiguator(title: str) -> str:
    return DISAMBIG_RE.sub("", title).strip()


def title_variants(page_id: str) -> list[tuple[str, int]]:
    """Return (title, priority); 0 = exact title, 1 = without disambiguator."""
    title = page_title(page_id)
    variants = [(title, 0)]
    stripped = strip_disambiguator(title)
    if stripped and stripped != title:
        variants.append((stripped, 1))
    return variants


def is_matchable_title(title: str, common_words: frozenset[str] | set[str]) -> bool:
    if len(title) < MIN_TITLE_CHARS:
        return False
    tokens = tokenize(title)
    if not tokens or len(tokens) > MAX_TITLE_TOKENS:
        return False
    if not any(ch.isalpha() for ch in title):
        return False  # years, numbers, punctuation-only
    if len(tokens) == 1:
        tok = tokens[0]
        if not tok[0].isupper():
            return False
        low = tok.lower()
        if low in STOPWORDS or low in CALENDAR_WORDS or low in common_words:
            return False
    return True


def build_title_index(
    page_ids, common_words: frozenset[str] | set[str] = frozenset()
) -> dict[tuple[str, ...], str]:
    """Token tuple -> page_id. Exact titles beat stripped ones; ties drop."""
    best: dict[tuple[str, ...], tuple[int, str | None]] = {}
    for page_id in page_ids:
        for title, priority in title_variants(page_id):
            if not is_matchable_title(title, common_words):
                continue
            key = tuple(tokenize(title))
            if priority == 1 and len(key) == 1:
                continue  # "Shiva" from "Shiva (film)" etc. is too ambiguous
            current = best.get(key)
            if current is None or priority < current[0]:
                best[key] = (priority, page_id)
            elif priority == current[0] and current[1] != page_id:
                best[key] = (priority, None)  # ambiguous at same priority
    return {k: v[1] for k, v in best.items() if v[1] is not None}


def _is_name_word(token: str) -> bool:
    return token[:1].isupper() and token.isalpha() and token.lower() not in STOPWORDS


def find_mentions(
    text: str, index: dict[tuple[str, ...], str], max_tokens: int = MAX_TITLE_TOKENS
) -> list[tuple[str, str]]:
    """Greedy longest, non-overlapping, token-boundary matches -> (page_id, surface).

    A single-token match glued to another capitalised word ("York" inside
    "New York Yankees") is part of a longer unknown name and is skipped.
    """
    spans = tokenize_spans(text)
    tokens = [s[0] for s in spans]
    out = []
    i, n = 0, len(tokens)
    while i < n:
        hit = None
        for size in range(min(max_tokens, n - i), 0, -1):
            page_id = index.get(tuple(tokens[i:i + size]))
            if page_id is not None:
                hit = (page_id, size)
                break
        if hit and hit[1] == 1 and (
            (i > 0 and _is_name_word(tokens[i - 1]))
            or (i + 1 < n and _is_name_word(tokens[i + 1]))
        ):
            hit = None
        if hit:
            page_id, size = hit
            out.append((page_id, text[spans[i][1]:spans[i + size - 1][2]]))
            i += size
        else:
            i += 1
    return out


def common_lowercase_words(passages, min_count: int = COMMON_WORD_MIN_LOWER_COUNT):
    counts: Counter = Counter()
    word = re.compile(r"\b[a-z]+\b")
    for text in passages:
        counts.update(word.findall(text))
    return frozenset(w for w, c in counts.items() if c >= min_count)


class MentionFinder:
    def __init__(self, corpus: Corpus):
        t0 = time.time()
        common = common_lowercase_words(corpus.passages.values())
        self.index = build_title_index(corpus.passages.keys(), common)
        self.build_seconds = time.time() - t0
        self.passages = corpus.passages

    def edges_for(self, source: str) -> list[dict]:
        text = self.passages.get(source)
        if not text:
            return []
        seen, edges = set(), []
        for target, surface in find_mentions(text, self.index):
            if target == source or target in seen or target not in self.passages:
                continue
            seen.add(target)
            edges.append({"source": source, "target": target, "surface": surface})
        return edges


# --------------------------------------------------------------------------
# Evaluation sets
# --------------------------------------------------------------------------


def eval_table_ids() -> list[str]:
    ids = set()
    with OUTCOMES_CSV.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            ids.add(row["table_id"])
    for q in json.loads(LIVE_EVAL_QUESTIONS.read_text()):
        ids.add(q["table_id"])
    return sorted(ids)


def used_question_ids() -> set[str]:
    ids = set()
    with OUTCOMES_CSV.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            ids.add(row["question_id"])
    for q in json.loads(LIVE_EVAL_QUESTIONS.read_text()):
        ids.add(q["question_id"])
    return ids


# --------------------------------------------------------------------------
# Neighbor rows
# --------------------------------------------------------------------------


def page_to_rows(corpus: Corpus) -> dict[str, list[tuple[str, int]]]:
    index: dict[str, list[tuple[str, int]]] = defaultdict(list)
    for table in corpus.tables.values():
        for r, row in enumerate(table.data):
            pages = {p for _, ps in row for p in ps}
            for p in pages:
                index[p].append((table.table_id, r))
    return index


def neighbor_rows_for_page(
    page_id: str,
    rows_by_page: dict[str, list[tuple[str, int]]],
    exclude_tables: set[str],
    cap: int = NEIGHBOR_CAP_PER_PAGE,
) -> list[tuple[str, int]]:
    """Rows in other tables, one per table first, sorted, capped."""
    candidates = sorted(
        (t, r) for t, r in rows_by_page.get(page_id, []) if t not in exclude_tables
    )
    first, rest, seen = [], [], set()
    for t, r in candidates:
        (rest if t in seen else first).append((t, r))
        seen.add(t)
    return (first + rest)[:cap]


def tables_linking(rows_by_page, page_id: str) -> int:
    return len({t for t, _ in rows_by_page.get(page_id, [])})


# --------------------------------------------------------------------------
# Build: tables / mentions / neighbor rows / stats
# --------------------------------------------------------------------------


def graph_counts(corpus: Corpus, table_ids) -> dict:
    rows = links = 0
    passages = set()
    for tid in table_ids:
        table = corpus.tables.get(tid)
        if table is None:
            continue
        rows += len(table.data)
        for r in range(len(table.data)):
            keys = {(l["page_id"], l["column"]) for l in table.row_links(r)
                    if l["page_id"] in corpus.passages}
            links += len(keys)
            passages.update(p for p, _ in keys)
    return {"tables": len([t for t in table_ids if t in corpus.tables]),
            "rows": rows, "passages": passages, "links_to": links}


def write_jsonl(path: Path, records) -> int:
    n = 0
    with path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            n += 1
    return n


def cmd_build(corpus: Corpus, out: Path, finder: MentionFinder | None = None) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    eval_ids = eval_table_ids()
    missing_tables = [t for t in eval_ids if t not in corpus.tables]
    (out / "tables.txt").write_text("\n".join(eval_ids) + "\n")

    eval_pages = set()
    for tid in eval_ids:
        if tid in corpus.tables:
            eval_pages |= corpus.tables[tid].linked_pages()
    eval_pages_with_text = sorted(p for p in eval_pages if p in corpus.passages)

    # MENTIONS
    finder = finder or MentionFinder(corpus)
    t0 = time.time()
    mention_edges = []
    for source in eval_pages_with_text:
        mention_edges.extend(finder.edges_for(source))
    mention_seconds = time.time() - t0
    write_jsonl(out / "mentions.jsonl", mention_edges)

    # Neighbor rows
    rows_by_page = page_to_rows(corpus)
    eval_set = set(eval_ids)
    hubs, neighbor_records = [], []
    for page_id in sorted(eval_pages):
        if tables_linking(rows_by_page, page_id) > HUB_MAX_TABLES:
            hubs.append(page_id)
            continue
        for tid, r in neighbor_rows_for_page(page_id, rows_by_page, eval_set):
            table = corpus.tables[tid]
            neighbor_records.append({
                "table_id": tid,
                "table_title": table.title,
                "row_index": r,
                "row_text": table.row_text(r),
                "shared_page_id": page_id,
                "links": table.row_links(r),
            })
    write_jsonl(out / "neighbor_rows.jsonl", neighbor_records)

    stats = compute_stats(corpus, eval_ids, mention_edges, neighbor_records)
    stats["inputs"] = {
        "eval_tables": len(eval_ids),
        "eval_tables_missing_from_corpus": missing_tables,
        "eval_linked_pages": len(eval_pages),
        "eval_linked_pages_with_text": len(eval_pages_with_text),
        "corpus_tables": len(corpus.tables),
        "corpus_passages": len(corpus.passages),
        "title_index_keys": len(finder.index),
    }
    stats["neighbor_rows"]["hub_pages_skipped"] = len(hubs)
    stats["neighbor_rows"]["hub_examples"] = hubs[:15]
    stats["timing_seconds"] = {
        "title_index": round(finder.build_seconds, 1),
        "mention_matching": round(mention_seconds, 1),
    }
    (out / "stats.json").write_text(json.dumps(stats, indent=2))
    print_summary(stats)
    return stats


def compute_stats(corpus, eval_ids, mention_edges, neighbor_records) -> dict:
    existing_ids = json.loads(GRAPH_TABLE_IDS.read_text())
    existing = graph_counts(corpus, existing_ids)
    evalg = graph_counts(corpus, eval_ids)
    union_ids = sorted(set(existing_ids) | set(eval_ids))
    union = graph_counts(corpus, union_ids)

    m_targets = {e["target"] for e in mention_edges}
    m_sources = {e["source"] for e in mention_edges}
    m_nodes = m_sources | m_targets
    target_counts = Counter(e["target"] for e in mention_edges)

    n_rows = {(r["table_id"], r["row_index"]) for r in neighbor_records}
    n_tables = {r["table_id"] for r in neighbor_records}
    n_links, n_pages = set(), set()
    for rec in neighbor_records:
        for l in rec["links"]:
            if l["page_id"] in corpus.passages:
                n_links.add((rec["table_id"], rec["row_index"], l["page_id"], l["column"]))
                n_pages.add(l["page_id"])

    def option(base, base_ids):
        base_passages = base["passages"]
        base_tables = set(base_ids)
        new_rows = {k for k in n_rows if k[0] not in base_tables}
        new_tables = {t for t in n_tables if t not in base_tables}
        new_links = {k for k in n_links if k[0] not in base_tables}
        passages = base_passages | m_nodes | n_pages
        nodes = base["tables"] + base["rows"] + len(passages) + len(new_rows) + len(new_tables)
        rels = (base["rows"] + base["links_to"] + len(mention_edges)
                + len(new_rows) + len(new_links))  # HAS_ROW + LINKS_TO + MENTIONS
        return {
            "tables": base["tables"] + len(new_tables),
            "rows": base["rows"] + len(new_rows),
            "passages": len(passages),
            "has_row": base["rows"] + len(new_rows),
            "links_to": base["links_to"] + len(new_links),
            "mentions": len(mention_edges),
            "total_nodes": nodes,
            "total_relationships": rels,
            "fits_aura_free": nodes <= AURA_FREE_NODES and rels <= AURA_FREE_RELATIONSHIPS,
            "node_pct_of_limit": round(100 * nodes / AURA_FREE_NODES, 1),
            "relationship_pct_of_limit": round(100 * rels / AURA_FREE_RELATIONSHIPS, 1),
        }

    def plain(c):
        return {"tables": c["tables"], "rows": c["rows"], "passages": len(c["passages"]),
                "links_to": c["links_to"],
                "nodes": c["tables"] + c["rows"] + len(c["passages"]),
                "relationships": c["rows"] + c["links_to"]}

    return {
        "mentions": {
            "edges": len(mention_edges),
            "distinct_sources": len(m_sources),
            "distinct_targets": len(m_targets),
            "distinct_nodes": len(m_nodes),
            "targets_outside_eval_linked_passages": len(m_targets - evalg["passages"]),
            "mean_edges_per_source": round(len(mention_edges) / max(1, len(m_sources)), 2),
            "top_targets": target_counts.most_common(15),
        },
        "neighbor_rows": {
            "records": len(neighbor_records),
            "distinct_rows": len(n_rows),
            "distinct_tables": len(n_tables),
            "distinct_shared_pages": len({r["shared_page_id"] for r in neighbor_records}),
            "links_to": len(n_links),
            "linked_passages": len(n_pages),
        },
        "graphs": {
            "existing_3654_tables_estimate": plain(existing),
            "eval_tables_only": plain(evalg),
            "existing_plus_eval": plain(union),
        },
        "options": {
            "A_existing_plus_eval_plus_multihop": option(union, union_ids),
            "B_replace_with_eval_plus_multihop": option(evalg, eval_ids),
        },
        "aura_free_limits": {"nodes": AURA_FREE_NODES, "relationships": AURA_FREE_RELATIONSHIPS},
        "notes": [
            "Node counts: Table + TableRow + Passage. Relationships: HAS_ROW + LINKS_TO "
            "(distinct row, page, column) + MENTIONS. Neighbor rows are counted as "
            "TableRow nodes with their own Table node, HAS_ROW and all their LINKS_TO; "
            "their linked passages are counted as Passage nodes.",
            "Existing graph estimate is recomputed from the corpus for the 3,654 ids; "
            "it ignores any Entity/HAS_ENTITY nodes from ingest_from_postgres.py.",
        ],
    }


def print_summary(stats: dict) -> None:
    m, n = stats["mentions"], stats["neighbor_rows"]
    print(f"MENTIONS: {m['edges']:,} edges, {m['distinct_sources']:,} sources, "
          f"{m['distinct_targets']:,} targets, {m['distinct_nodes']:,} distinct nodes")
    print(f"Neighbor rows: {n['records']:,} records, {n['distinct_rows']:,} rows in "
          f"{n['distinct_tables']:,} tables, {n['links_to']:,} LINKS_TO, "
          f"{n.get('hub_pages_skipped', 0):,} hub pages skipped")
    for name, g in stats["graphs"].items():
        print(f"{name}: {g['nodes']:,} nodes / {g['relationships']:,} rels")
    for name, o in stats["options"].items():
        verdict = "fits" if o["fits_aura_free"] else "EXCEEDS"
        print(f"{name}: {o['total_nodes']:,} nodes ({o['node_pct_of_limit']}%) / "
              f"{o['total_relationships']:,} rels ({o['relationship_pct_of_limit']}%) "
              f"-> {verdict} Aura Free")


# --------------------------------------------------------------------------
# Natural two-hop measurement
# --------------------------------------------------------------------------


def norm(text: str) -> str:
    return " ".join(str(text).lower().split())


def contains(haystacks, needle: str) -> bool:
    needle = norm(needle)
    return bool(needle) and any(needle in norm(h) for h in haystacks)


NUMBER_WORDS = frozenset(
    "zero one two three four five six seven eight nine ten eleven twelve once "
    "thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty thirty "
    "forty fifty hundred twice thrice".split()
)


def looks_numeric(answer: str) -> bool:
    """Counts, differences, amounts: likely computed, so string hits are coincidental."""
    tokens = norm(answer).split()
    return bool(tokens) and (bool(re.match(r"^[\d.,:%$£€-]+[a-z]*$", tokens[0]))
                             or tokens[0] in NUMBER_WORDS)


def load_questions() -> list[dict]:
    out = []
    for split in ("dev", "train"):
        for q in json.loads((QUESTIONS_DIR / f"{split}.traced.json").read_text()):
            q["_split"] = split
            out.append(q)
    return out


def cmd_natural(corpus: Corpus, out: Path, finder: MentionFinder | None = None) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    used = used_question_ids()
    questions = [q for q in load_questions() if q["question_id"] not in used]
    finder = finder or MentionFinder(corpus)
    rows_by_page = page_to_rows(corpus)

    counts = Counter()
    examples = defaultdict(list)
    for q in questions:
        table = corpus.tables.get(q["table_id"])
        answer = q.get("answer-text", "")
        if table is None or not norm(answer):
            counts["skipped_no_table_or_answer"] += 1
            continue
        counts["considered"] += 1
        if contains(table.cell_texts(), answer):
            counts["in_table"] += 1
            continue
        pages = [p for p in table.linked_pages() if p in corpus.passages]
        if contains((corpus.passages[p] for p in pages), answer):
            counts["in_linked_passage"] += 1
            continue
        counts["not_in_table_or_linked_passages"] += 1
        targets = {e["target"] for p in pages for e in finder.edges_for(p)}
        targets -= set(pages)
        in_mention = contains((corpus.passages[t] for t in targets), answer)
        neighbor_texts = []
        for p in pages:
            if tables_linking(rows_by_page, p) > HUB_MAX_TABLES:
                continue
            for tid, r in neighbor_rows_for_page(p, rows_by_page, {table.table_id}):
                neighbor_texts.append(corpus.tables[tid].row_text(r))
        in_neighbor = contains(neighbor_texts, answer)
        if in_mention:
            counts["found_via_mentions_hop"] += 1
        if in_neighbor:
            counts["found_via_neighbor_row"] += 1
        if in_mention or in_neighbor:
            counts["found_via_any_second_hop"] += 1
            if not looks_numeric(answer):
                counts["found_via_any_second_hop_non_numeric"] += 1
                examples["second_hop_non_numeric"].append({
                    "question_id": q["question_id"], "question": q["question"],
                    "answer": answer, "table_id": q["table_id"]})
            if len(examples["second_hop"]) < 20:
                examples["second_hop"].append({
                    "question_id": q["question_id"], "split": q["_split"],
                    "question": q["question"], "answer": answer,
                    "via_mentions": in_mention, "via_neighbor_row": in_neighbor})
        elif len(examples["unfound"]) < 20:
            examples["unfound"].append({
                "question_id": q["question_id"], "question": q["question"],
                "answer": answer, "table_id": q["table_id"]})
    result = {
        "questions_dev_train_total": len(questions) + sum(
            1 for q in load_questions() if q["question_id"] in used),
        "excluded_used_ids": len(used),
        "counts": dict(counts),
        "method": "case-insensitive whitespace-normalised substring match of answer-text "
                  "against all table cells+headers, then passages linked from the table, "
                  "then (only for misses) MENTIONS targets of those passages and neighbor "
                  "rows (hub/cap rules as in neighbor_rows.jsonl).",
        "examples": examples,
    }
    (out / "natural_two_hop.json").write_text(json.dumps(result, indent=2, ensure_ascii=False))
    print(json.dumps(result["counts"], indent=2))
    return result


# --------------------------------------------------------------------------
# Constructed probe set
# --------------------------------------------------------------------------


PROBE_SCHEMA = {
    "type": "object",
    "properties": {
        "answer": {"type": "string"},
        "question": {"type": "string"},
    },
    "required": ["answer", "question"],
}

PROBE_PROMPT = """You write one question for a two-hop reading test.

TABLE ROW (from table "{table_title}"):
{row_text}

PASSAGE A (about "{a_title}", linked from the row cell "{cell_text}"):
{a_text}

PASSAGE B (about "{b_title}", mentioned inside Passage A):
{b_text}

Rules:
1. Pick a short factual answer (1 to 5 words: a date, year, number, place or name) copied EXACTLY, character for character, from PASSAGE B. It must NOT appear in the table row or in PASSAGE A.
2. Write a question whose answer is that span. The question must refer to the row entity "{cell_text}" by name and describe "{b_title}" only indirectly through its relation to "{cell_text}" (for example "the city where X was born", "the team X played for"). Never write the words "{b_title}" in the question.
3. The question must not contain the answer.
Return JSON with keys "answer" and "question"."""


def validate_probe(
    question: str,
    answer: str,
    passage_b: str,
    passage_a: str,
    table_cells: list[str],
    b_page_id: str,
    row_cells: list[str],
) -> list[str]:
    """Return a list of failure reasons (empty list = valid)."""
    reasons = []
    answer = " ".join(answer.split())
    q_norm = norm(question)
    if not answer:
        return ["empty_answer"]
    if len(tokenize(answer)) > 8:
        reasons.append("answer_too_long")
    if norm(answer) in STOPWORDS or len(answer) < 2:
        reasons.append("answer_trivial")
    if answer not in " ".join(passage_b.split()):
        reasons.append("answer_not_verbatim_in_b")
    if norm(answer) in norm(passage_a):
        reasons.append("answer_in_passage_a")
    if contains(table_cells, answer):
        reasons.append("answer_in_table")
    if norm(answer) in q_norm:
        reasons.append("answer_in_question")
    b_titles = {norm(t) for t, _ in title_variants(b_page_id)}
    if any(t and t in q_norm for t in b_titles):
        reasons.append("question_names_b_title")
    if not any(len(norm(c)) >= 3 and norm(c) in q_norm for c in row_cells):
        reasons.append("question_missing_row_entity")
    return reasons


def ollama_chat(prompt: str, timeout: float = 180) -> dict:
    body = json.dumps({
        "model": OLLAMA_MODEL,
        "stream": False,
        "think": False,
        "format": PROBE_SCHEMA,
        "options": {"temperature": 0},
        "messages": [{"role": "user", "content": prompt}],
    }).encode()
    req = urllib.request.Request(OLLAMA_URL, data=body,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        content = json.loads(resp.read())["message"]["content"]
    return json.loads(content)


def candidate_chains(corpus: Corpus, finder: MentionFinder, eval_ids, seed: int = 13):
    """Row -> passage A -> MENTIONS -> passage B, B not linked from the table."""
    rng = random.Random(seed)
    per_table = []
    for tid in eval_ids:
        table = corpus.tables.get(tid)
        if table is None:
            continue
        table_pages = table.linked_pages()
        chains = []
        for r in range(len(table.data)):
            for link in table.row_links(r):
                a = link["page_id"]
                if a not in corpus.passages:
                    continue
                for edge in finder.edges_for(a):
                    b = edge["target"]
                    if b in table_pages or len(corpus.passages[b]) < 200:
                        continue
                    chains.append({"table_id": tid, "row_index": r, "cell_text": link["cell_text"],
                                   "passage_a": a, "passage_b": b, "surface": edge["surface"]})
        rng.shuffle(chains)
        if chains:
            per_table.append(chains)
    rng.shuffle(per_table)
    # round-robin across tables for diversity
    depth = 0
    while any(depth < len(c) for c in per_table):
        for chains in per_table:
            if depth < len(chains):
                yield chains[depth]
        depth += 1


def _trim(text: str, limit: int = 1500) -> str:
    return text if len(text) <= limit else text[:limit] + " ..."


def cmd_probe(corpus: Corpus, out: Path, finder: MentionFinder | None = None,
              max_items: int = 100, max_attempts: int = 400, per_table: int = 2) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    finder = finder or MentionFinder(corpus)
    eval_ids = eval_table_ids()
    items, refs = [], {}
    reasons_count = Counter()
    used_per_table = Counter()
    used_rows, used_b = set(), set()
    attempts = errors = 0
    t0 = time.time()
    for chain in candidate_chains(corpus, finder, eval_ids):
        if len(items) >= max_items or attempts >= max_attempts:
            break
        key_row = (chain["table_id"], chain["row_index"])
        if used_per_table[chain["table_id"]] >= per_table or key_row in used_rows \
                or chain["passage_b"] in used_b:
            continue
        table = corpus.tables[chain["table_id"]]
        a_text, b_text = corpus.passages[chain["passage_a"]], corpus.passages[chain["passage_b"]]
        prompt = PROBE_PROMPT.format(
            table_title=table.title, row_text=table.row_text(chain["row_index"]),
            a_title=page_title(chain["passage_a"]), cell_text=chain["cell_text"],
            a_text=_trim(a_text), b_title=page_title(chain["passage_b"]), b_text=_trim(b_text))
        attempts += 1
        try:
            gen = ollama_chat(prompt)
        except Exception as exc:  # noqa: BLE001 - offline best effort
            errors += 1
            reasons_count[f"llm_error:{type(exc).__name__}"] += 1
            continue
        question = " ".join(str(gen.get("question", "")).split())
        answer = " ".join(str(gen.get("answer", "")).split())
        row_cells = [str(c[0]) for c in table.data[chain["row_index"]]]
        reasons = validate_probe(question, answer, b_text, a_text, table.cell_texts(),
                                 chain["passage_b"], row_cells)
        if reasons:
            reasons_count.update(reasons)
            continue
        qid = "syn2hop_" + hashlib.sha1(
            f"{chain['table_id']}|{chain['row_index']}|{chain['passage_b']}".encode()
        ).hexdigest()[:12]
        items.append({
            "question_id": qid,
            "question": question,
            "table_id": chain["table_id"],
            "synthetic": True,
            "chain": {"row_index": chain["row_index"], "cell_text": chain["cell_text"],
                      "passage_a": chain["passage_a"], "passage_b": chain["passage_b"],
                      "mention_surface": chain["surface"]},
        })
        refs[qid] = {"answer": answer}
        used_per_table[chain["table_id"]] += 1
        used_rows.add(key_row)
        used_b.add(chain["passage_b"])
        if attempts % 20 == 0:
            print(f"  attempts={attempts} valid={len(items)} ({time.time() - t0:.0f}s)",
                  flush=True)

    (out / "probe_questions.json").write_text(json.dumps(items, indent=2, ensure_ascii=False))
    (out / "probe_references.json").write_text(json.dumps(refs, indent=2, ensure_ascii=False))
    summary = {"attempts": attempts, "valid": len(items), "llm_errors": errors,
               "rejections": dict(reasons_count.most_common()),
               "tables": len(used_per_table), "seconds": round(time.time() - t0)}
    (out / "probe_generation.json").write_text(json.dumps(summary, indent=2))
    write_probe_report(out, summary, items, refs)
    print(json.dumps(summary, indent=2))
    return summary


def write_probe_report(out: Path, summary: dict, items, refs) -> None:
    natural_path = out / "natural_two_hop.json"
    natural = json.loads(natural_path.read_text()) if natural_path.exists() else None
    lines = [
        "# Graph multi-hop probe report",
        "",
        "> **The probe set in this folder is CONSTRUCTED / SYNTHETIC.** Questions were "
        f"generated by the local model `{OLLAMA_MODEL}` from real WikiTables-WithLinks "
        "rows and passages. They are NOT HybridQA questions and must never be reported "
        "as HybridQA results. Question ids start with `syn2hop_`.",
        "",
        "## 1. Natural two-hop questions in HybridQA (measured)",
        "",
    ]
    if natural:
        c = natural["counts"]
        lines += [
            f"Dev+train questions after excluding {natural['excluded_used_ids']:,} already-used "
            f"ids: {c.get('considered', 0):,} considered.",
            "",
            "| Where the answer-text is first found | Questions |",
            "|---|---|",
            f"| Table cells / headers | {c.get('in_table', 0):,} |",
            f"| Passages linked from the table (1 hop) | {c.get('in_linked_passage', 0):,} |",
            f"| Neither (0/1-hop miss) | {c.get('not_in_table_or_linked_passages', 0):,} |",
            f"| ...of which found in a MENTIONS target passage | {c.get('found_via_mentions_hop', 0):,} |",
            f"| ...of which found in a neighbor row | {c.get('found_via_neighbor_row', 0):,} |",
            f"| ...of which found via either second hop | {c.get('found_via_any_second_hop', 0):,} |",
            f"| ...of which the answer is not a number/count (likely genuine) | {c.get('found_via_any_second_hop_non_numeric', 0):,} |",
            "",
            f"Method: {natural['method']}",
            "",
            "HybridQA guarantees answers lie in the table or a passage linked from it, so the "
            "0/1-hop misses are mostly normalisation artefacts (tokenisation, numeric "
            "formatting, computed answers). A second-hop hit for such a question is usually "
            "a coincidental string match, not evidence that a second hop is required. "
            "This is why a constructed probe set is needed to test graph multi-hop value.",
            "",
        ]
    else:
        lines += ["(natural_two_hop.json not found - run the `natural` command)", ""]
    lines += [
        "## 2. Constructed two-hop probe set",
        "",
        "Chain: eval-table row -> linked passage A -> MENTIONS -> passage B, where B is "
        "not linked from the table. The model picks an answer span from B and writes a "
        "question naming the row entity. Code validation keeps an item only if: the "
        "answer occurs verbatim in B; it does not occur (case-insensitive) in any table "
        "cell/header or in passage A; the question names a cell value of the row; the "
        "question contains neither B's title (with or without disambiguator) nor the "
        "answer; answer is at most 8 tokens. Max 2 items per table, one per row, one per "
        "passage B.",
        "",
        f"- Generation attempts: {summary['attempts']}",
        f"- Items surviving validation: **{summary['valid']}** across {summary['tables']} tables",
        f"- LLM errors: {summary['llm_errors']}",
        f"- Rejection reasons (an item can fail several): `{json.dumps(summary['rejections'])}`",
        "",
        "Caveats: validation is string-based; it does not prove the question is "
        "unambiguous or that the answer is the only correct one. The answer could also "
        "be present in other corpus passages reachable by dense retrieval (Pinecone holds "
        "all passages), so this tests whether the graph helps, not that only the graph "
        "can answer. Manually spot-check before drawing conclusions.",
        "",
        "Files: `probe_questions.json` (question_id, question, table_id, synthetic, chain), "
        "`probe_references.json` ({qid: {answer}}), `probe_generation.json`.",
        "",
        "## Examples",
        "",
    ]
    for item in items[:8]:
        ch = item["chain"]
        lines.append(f"- **{item['question']}** -> `{refs[item['question_id']]['answer']}`  "
                     f"(table `{item['table_id']}` row {ch['row_index']}; A `{ch['passage_a']}` "
                     f"-> B `{ch['passage_b']}`)")
    (out / "probe_report.md").write_text("\n".join(lines) + "\n")


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("command", choices=["build", "natural", "probe", "all"])
    parser.add_argument("--out", type=Path, default=OUT_DIR)
    parser.add_argument("--zip", type=Path, default=CORPUS_ZIP)
    parser.add_argument("--max-items", type=int, default=100)
    parser.add_argument("--max-attempts", type=int, default=400)
    args = parser.parse_args(argv)

    t0 = time.time()
    corpus = load_corpus(args.zip)
    print(f"Loaded {len(corpus.tables):,} tables, {len(corpus.passages):,} passages "
          f"({time.time() - t0:.0f}s)", flush=True)
    finder = MentionFinder(corpus)
    print(f"Title index: {len(finder.index):,} keys ({finder.build_seconds:.0f}s)", flush=True)
    if args.command in ("build", "all"):
        cmd_build(corpus, args.out, finder)
    if args.command in ("natural", "all"):
        cmd_natural(corpus, args.out, finder)
    if args.command in ("probe", "all"):
        cmd_probe(corpus, args.out, finder, args.max_items, args.max_attempts)
    return 0


if __name__ == "__main__":
    sys.exit(main())
