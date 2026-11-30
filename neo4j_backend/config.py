"""Environment-based configuration for the HeteroRAG Neo4j backend."""

import os
from dataclasses import dataclass
from pathlib import Path

ENV_FILE = Path(__file__).resolve().parents[1] / ".env.neo4j"


@dataclass(frozen=True)
class Neo4jConfig:
    uri: str = os.getenv("NEO4J_URI", "bolt://localhost:7687")
    user: str = os.getenv("NEO4J_USER", "neo4j")
    password: str = os.getenv("NEO4J_PASSWORD", "")
    database: str = os.getenv("NEO4J_DATABASE", "neo4j")


@dataclass(frozen=True)
class PostgresConfig:
    host: str = os.getenv("POSTGRES_HOST", "localhost")
    port: int = int(os.getenv("POSTGRES_PORT", "5432"))
    dbname: str = os.getenv("POSTGRES_DB", "hybridqa")
    user: str = os.getenv("POSTGRES_USER", "")
    password: str = os.getenv("POSTGRES_PASSWORD", "")
    source_view: str = os.getenv("POSTGRES_SOURCE_VIEW", "hybridqa.rag_rows")


def neo4j_config(env_file: Path = ENV_FILE) -> Neo4jConfig:
    """Read .env.neo4j (Aura download format); environment variables take precedence."""
    values = {}
    if env_file.exists():
        for line in env_file.read_text(encoding="utf-8-sig").splitlines():
            if "=" in line and not line.lstrip().startswith("#"):
                key, value = line.split("=", 1)
                values[key.strip()] = value.strip().strip('"').strip("'")
    values.update({k: v for k, v in os.environ.items() if k.startswith("NEO4J_")})
    return Neo4jConfig(
        uri=values.get("NEO4J_URI", Neo4jConfig.uri),
        user=values.get("NEO4J_USERNAME") or values.get("NEO4J_USER") or "neo4j",
        password=values.get("NEO4J_PASSWORD", ""),
        database=values.get("NEO4J_DATABASE", "neo4j"),
    )
