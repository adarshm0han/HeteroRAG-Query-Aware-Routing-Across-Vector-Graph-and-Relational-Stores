"""Seed a local PostgreSQL with the MMQA corpus, reusing postgres/pipeline.py unchanged."""
import json, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "postgres"))
import pipeline
pipeline.DATA = HERE / "data"
pipeline.ROOT = HERE / "pgroot"
manifest = {}
import zipfile
with zipfile.ZipFile(pipeline.DATA / "corpus.zip") as z:
    for info in z.infolist():
        rel = info.filename.split("/", 1)[1]
        payload = z.read(info)
        manifest[rel] = {"path": rel, "sha256": pipeline.digest(payload), "bytes": len(payload)}
pipeline.write_json(pipeline.DATA / "manifest.json", manifest)
pipeline.write_json(pipeline.DATA / "sources.json", {"corpus": "allenai/multimodalqa MMQA dev (converted)"})
pipeline.seed(".env.local")
