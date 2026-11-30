"""Embed MMQA pages with the project's model and upload to a separate Pinecone index."""
import os, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "vector"))
import types
for _m in ("pyarrow", "pyarrow.parquet"):
    sys.modules.setdefault(_m, types.ModuleType(_m))  # parquet output is not used here
import pipeline as vp
from sentence_transformers import SentenceTransformer

INDEX = "mmqa-passages"
passages = vp.load_passages(archive_path=HERE / "data" / "corpus.zip")
print(len(passages), "passages")
model = SentenceTransformer(vp.MODEL, device=vp.pick_device())
emb = model.encode([f"{p['title']}. {p['text']}" for p in passages], batch_size=64,
                   normalize_embeddings=True, convert_to_numpy=True)
vp.load_env()
os.environ["PINECONE_INDEX"] = INDEX
index = vp.get_index(create=True)
for s in range(0, len(passages), vp.UPSERT_BATCH):
    index.upsert(vectors=[{"id": vp.record_id(p["passage_id"]), "values": e.tolist(), "metadata": vp.to_metadata(p)}
                          for p, e in zip(passages[s:s + vp.UPSERT_BATCH], emb[s:s + vp.UPSERT_BATCH])])
print("upserted", len(passages), "into", INDEX)
