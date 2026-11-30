"""Build MENTIONS and cross-table rows for the MMQA corpus with neo4j_backend.multihop_data."""
import sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from neo4j_backend import multihop_data as md
tables = (HERE / "data" / "tables.txt").read_text().split()
md.eval_table_ids = lambda: tables
corpus = md.load_corpus(HERE / "data" / "corpus.zip")
md.cmd_build(corpus, HERE / "data" / "graph")
