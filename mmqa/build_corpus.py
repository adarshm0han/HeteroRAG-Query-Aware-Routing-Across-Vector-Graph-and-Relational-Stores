"""Convert MultiModalQA dev (table + text multi-hop questions) to the HybridQA corpus layout.

Output (mmqa/data/):
  corpus.zip       WikiTables-WithLinks-<rev>/tables_tok/<id>.json and request_tok/<id>.json
  questions.json   [{question_id, question, table_id}]
  references.json  {question_id: {answer, type}}
  tables.txt       evaluation table ids
  selection.json   counts and the question types kept

A cell link becomes a passage link only when MMQA has a text document with that title.
Each table's request_tok also holds the question's candidate text documents (gold and
distractors), so Pinecone's table filter sees the same pool that MMQA provides.
Images are dropped; only question types made of TableQ and TextQ are kept.
"""
import gzip
import json
import random
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
RAW, OUT = HERE / "raw", HERE / "data"
REVISION = "dc066e1a6d5281511d8b73a6107d5ad2824cc2b2"  # prefix the loaders expect
PREFIX = f"WikiTables-WithLinks-{REVISION}/"
TYPES = {
    "Compose(TextQ,TableQ)",
    "Compose(TableQ,TextQ)",
    "Compare(TableQ,Compose(TableQ,TextQ))",
    "Intersect(TableQ,TextQ)",
}
SAMPLE, SEED = 200, "heterorag-mmqa-v1"


def lines(name):
    with gzip.open(RAW / name, "rt", encoding="utf-8") as f:
        for line in f:
            yield json.loads(line)


def page_id(title):
    return "/wiki/" + title.replace(" ", "_")


def main():
    questions = [
        q for q in lines("MMQA_dev.jsonl.gz")
        if q["metadata"]["type"] in TYPES and len(q["answers"]) == 1
    ]
    random.Random(SEED).shuffle(questions)
    questions = sorted(questions[:SAMPLE], key=lambda q: q["qid"])
    table_ids = {q["metadata"]["table_id"] for q in questions}
    pools = {}
    for q in questions:
        pools.setdefault(q["metadata"]["table_id"], set()).update(q["metadata"]["text_doc_ids"])

    tables = {t["id"]: t for t in lines("MMQA_tables.jsonl.gz") if t["id"] in table_ids}
    texts_by_id, texts_by_title = {}, {}
    for doc in lines("MMQA_texts.jsonl.gz"):
        texts_by_id[doc["id"]] = doc
        texts_by_title.setdefault(doc["title"], doc)

    OUT.mkdir(parents=True, exist_ok=True)
    links = pool_pages = 0
    with zipfile.ZipFile(OUT / "corpus.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for tid in sorted(tables):
            t = tables[tid]
            passages = {}

            def cell(c):
                nonlocal links
                pages = []
                for link in c.get("links", []):
                    doc = texts_by_title.get(link.get("wiki_title", ""))
                    if doc and doc["text"].strip():
                        pid = page_id(doc["title"])
                        passages[pid] = doc["text"]
                        if pid not in pages:
                            pages.append(pid)
                links += len(pages)
                return [c.get("text", ""), pages]

            header = [[h["column_name"], []] for h in t["table"]["header"]]
            data = [[cell(c) for c in row] for row in t["table"]["table_rows"]]
            width = len(header)
            data = [(row + [["", []]] * width)[:width] for row in data]
            for doc_id in sorted(pools[tid]):
                doc = texts_by_id.get(doc_id)
                if doc and doc["text"].strip():
                    pid = page_id(doc["title"])
                    pool_pages += pid not in passages
                    passages.setdefault(pid, doc["text"])
            table = {
                "title": f'{t["title"]} - {t["table"]["table_name"]}',
                "url": t["url"],
                "header": header,
                "data": data,
                "intro": "",
                "section_title": t["table"]["table_name"],
            }
            z.writestr(PREFIX + f"tables_tok/{tid}.json", json.dumps(table, ensure_ascii=False))
            z.writestr(PREFIX + f"request_tok/{tid}.json", json.dumps(passages, ensure_ascii=False))

    public = [
        {"question_id": q["qid"], "question": q["question"], "table_id": q["metadata"]["table_id"]}
        for q in questions
    ]
    references = {
        q["qid"]: {"answer": str(q["answers"][0]["answer"]), "type": q["metadata"]["type"]}
        for q in questions
    }
    (OUT / "questions.json").write_text(json.dumps(public, indent=1))
    (OUT / "references.json").write_text(json.dumps(references, indent=1))
    (OUT / "tables.txt").write_text("\n".join(sorted(tables)) + "\n")
    types = {}
    for q in questions:
        types[q["metadata"]["type"]] = types.get(q["metadata"]["type"], 0) + 1
    selection = {
        "questions": len(questions), "tables": len(tables), "cell_links": links,
        "pool_only_pages": pool_pages, "types": types, "seed": SEED,
    }
    (OUT / "selection.json").write_text(json.dumps(selection, indent=1))
    print(json.dumps(selection, indent=1))


if __name__ == "__main__":
    main()
