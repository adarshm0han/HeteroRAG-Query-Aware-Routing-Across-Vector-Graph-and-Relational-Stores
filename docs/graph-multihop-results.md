# Graph multi-hop: method and results

## What changed in the graph

```text
old graph (table_bounded_v1)          new graph (multihop_mentions_cross_table_v1)

Table ─HAS_ROW→ Row ─LINKS_TO→ Page   Table ─HAS_ROW→ Row ─LINKS_TO→ Page A ─MENTIONS→ Page B   (SECOND_HOP)
                                                         Row ─LINKS_TO→ Page ←LINKS_TO─ Row of another table   (CROSS_TABLE)
```

- The old graph reaches only the pages that one row of the question's table links to.
- The new graph adds two paths:
  1. A second hop from a linked page to a page that it mentions (`MENTIONS`, title match).
  2. Rows of other tables that link to the same page.
- PostgreSQL and Pinecone cannot follow page-to-page links. The second hop is the only evidence that the graph alone gives.
- The direction of the second hop is fixed: row → page A → page B. The graph does not follow a hop from text back to a table.

## Test 1: constructed two-hop probe (100 questions, synthetic)

| Condition | EM | F1 |
|---|---|---|
| All stores, new graph | 11.0 | 16.1 |
| All stores, old graph | 0.0 | 0.3 |
| PostgreSQL + Pinecone | 0.0 | 0.3 |

- New vs old graph: +15.8 F1, 95% CI [9.4, 22.9].
- Caveat: we built the questions from the same `MENTIONS` edges that the graph follows. This test shows that the graph can use its chains. It does not show that real users ask such questions.

## Test 2: real HybridQA held-out dev (80 questions, one hop)

| Condition | EM | F1 | Median time |
|---|---|---|---|
| All stores, new graph | 53.8 | 59.1 | 29.5 s |
| All stores, old graph | 56.2 | 62.1 | 30.7 s |

- New vs old graph: −2.9 F1, 95% CI [−12.2, 6.3]. The difference is not significant.
- The new graph sends about two times more Neo4j requests.
- HybridQA questions need one hop. The second hop has nothing to add here.

## Test 3: real multi-hop MultiModalQA dev (200 questions)

MultiModalQA (MMQA) questions need both a table and a text page. We kept only these question types:

| Type | Questions | Path |
|---|---|---|
| `Compose(TextQ,TableQ)` | 104 | text → table |
| `Compare(TableQ,Compose(TableQ,TextQ))` | 40 | table → text, then compare |
| `Compose(TableQ,TextQ)` | 34 | table → text |
| `Intersect(TableQ,TextQ)` | 22 | table and text, then intersect |

Results (from `mmqa/results/summary.json`):

| Condition | n | EM | F1 | Median time |
|---|---|---|---|---|
| All stores, new graph | 200 | 37.0 | 41.7 | 22.9 s |
| All stores, old graph | 200 | 35.5 | 39.4 | 22.4 s |
| PostgreSQL + Pinecone | 200 | 36.0 | 40.3 | 21.9 s |

F1 per question type:

| Type | New graph | Old graph | PostgreSQL + Pinecone |
|---|---|---|---|
| `Compose(TextQ,TableQ)` | 36.5 | 35.0 | 36.1 |
| `Compare(TableQ,Compose(TableQ,TextQ))` | 47.5 | 37.5 | 40.0 |
| `Compose(TableQ,TextQ)` | 51.2 | 51.2 | 50.0 |
| `Intersect(TableQ,TextQ)` | 40.9 | 45.5 | 45.5 |

- New vs old graph: +2.3 F1, 95% CI [−1.9, 6.9]. The difference is not significant. 14 questions improved and 8 got worse.
- New graph vs PostgreSQL + Pinecone: +1.4 F1, 95% CI [−3.9, 6.8]. Not significant. 21 better, 15 worse.
- Old graph vs PostgreSQL + Pinecone: −0.9 F1, 95% CI [−5.2, 3.7]. The old graph adds nothing.
- The largest gain is on `Compare` questions: +10 F1 vs the old graph, +7.5 vs PostgreSQL + Pinecone.
- The new graph adds almost no time.
- Caveats:
  - Only 84 of the 279 gold text pages have a link from a table cell. The corpus has 508 `MENTIONS` edges.
  - More than half of the questions go from text to table. The second hop cannot follow that direction.
  - The gold answers include units and yes/no answers. This lowers F1 for all conditions by the same amount.

## Statistics

All CIs are paired bootstrap CIs, with resampling by table (2,000 draws).

## How to reproduce the MMQA test

1. Download `MMQA_dev.jsonl.gz`, `MMQA_tables.jsonl.gz` and `MMQA_texts.jsonl.gz` from the `allenai/multimodalqa` dataset into `mmqa/raw/`.
2. Run `python mmqa/build_corpus.py`. This writes `mmqa/data/` (corpus, questions, references).
3. Start a local PostgreSQL and a local Neo4j. Then seed the stores:
   - `python mmqa/seed_postgres.py` (uses `mmqa/pgroot/.env.local` for `DATABASE_URL_UNPOOLED`).
   - `python mmqa/seed_pinecone.py` (index `mmqa-passages`).
   - `python mmqa/build_graph.py`, then `python -m neo4j_backend.ingest_multihop --corpus mmqa/data/corpus.zip --tables mmqa/data/tables.txt --mentions mmqa/data/graph/mentions.jsonl --neighbor-rows mmqa/data/graph/neighbor_rows.jsonl`.
4. Set `DATABASE_URL`, `PINECONE_INDEX=mmqa-passages` and the `NEO4J_*` variables for the local stores. Then run each condition:

   ```bash
   python -m routing --questions mmqa/data/questions.json --output mmqa/runs/newgraph-part0 \
     --option all --graph-policy multihop_mentions_cross_table_v1 \
     --graph-catalog mmqa/data/graph-table-ids.json --references mmqa/data/references.json --continue-on-error
   ```

   Use `--graph-policy table_bounded_v1` for the old graph, and `--option postgres_pinecone` for the baseline. Do not use `--routing-catalog`, because it accepts only the pinned HybridQA corpus.
5. Run `python mmqa/score.py`. This writes `mmqa/results/scores.json` and `mmqa/results/summary.json`.
