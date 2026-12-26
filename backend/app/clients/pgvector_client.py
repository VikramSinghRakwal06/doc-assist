import re
import uuid
from dataclasses import dataclass

import psycopg
from pgvector import Vector
from pgvector.psycopg import register_vector
from psycopg import sql

from app.config.settings import settings
from app.schemas.chunk import ChunkPayload

_CHUNK_ID_NAMESPACE = uuid.UUID("6f1c2a52-3c1e-4c55-9a43-1d0b6c2f8e17")
_UPSERT_BATCH_SIZE = 100


def _table() -> sql.Identifier:
    name = settings.PGVECTOR_TABLE
    if not re.fullmatch(r"[a-z][a-z0-9_]*", name):
        raise ValueError("PGVECTOR_TABLE must contain lowercase letters, digits, and underscores")
    return sql.Identifier(name)


def _connect():
    connection = psycopg.connect(settings.DATABASE_URL)
    register_vector(connection)
    return connection


def ensure_collection() -> None:
    """Ensure the configured pgvector table exists; production schema is managed by Alembic."""
    table = _table()
    index = sql.Identifier(f"{settings.PGVECTOR_TABLE}_embedding_hnsw_idx")
    with _connect() as connection:
        connection.execute("CREATE EXTENSION IF NOT EXISTS vector")
        connection.execute(
            sql.SQL(
                "CREATE TABLE IF NOT EXISTS {} ("
                "chunk_id text PRIMARY KEY, document_id integer NOT NULL, "
                "version integer NOT NULL, chunk_index integer NOT NULL, "
                "filename varchar(255) NOT NULL, page integer, "
                "content_hash varchar(64) NOT NULL, source_url varchar(2048), "
                "text text NOT NULL, embedding vector({}) NOT NULL)"
            ).format(table, sql.Literal(settings.EMBEDDING_DIMENSIONS))
        )
        connection.execute(
            sql.SQL(
                "CREATE INDEX IF NOT EXISTS {} ON {} USING hnsw (embedding vector_cosine_ops)"
            ).format(index, table)
        )


def clear_chunks() -> None:
    with _connect() as connection:
        connection.execute(sql.SQL("TRUNCATE TABLE {}").format(_table()))


def drop_collection() -> None:
    with _connect() as connection:
        connection.execute(sql.SQL("DROP TABLE IF EXISTS {}").format(_table()))


def make_chunk_id(document_id: int, version: int, chunk_index: int) -> str:
    """Deterministic ID: re-indexing the same version overwrites instead of duplicating."""
    return str(uuid.uuid5(_CHUNK_ID_NAMESPACE, f"{document_id}:{version}:{chunk_index}"))


def upsert_chunks(payloads: list[ChunkPayload], vectors: list[list[float]]) -> None:
    """Store chunks with their vectors and wait for every database write to commit."""
    if len(payloads) != len(vectors):
        raise ValueError(f"Got {len(payloads)} payloads but {len(vectors)} vectors")

    query = sql.SQL(
        "INSERT INTO {} (chunk_id, document_id, version, chunk_index, filename, page, "
        "content_hash, source_url, text, embedding) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s) "
        "ON CONFLICT (chunk_id) DO UPDATE SET document_id = EXCLUDED.document_id, "
        "version = EXCLUDED.version, chunk_index = EXCLUDED.chunk_index, "
        "filename = EXCLUDED.filename, page = EXCLUDED.page, "
        "content_hash = EXCLUDED.content_hash, source_url = EXCLUDED.source_url, "
        "text = EXCLUDED.text, embedding = EXCLUDED.embedding"
    ).format(_table())
    with _connect() as connection:
        for start in range(0, len(payloads), _UPSERT_BATCH_SIZE):
            batch = zip(
                payloads[start : start + _UPSERT_BATCH_SIZE],
                vectors[start : start + _UPSERT_BATCH_SIZE],
                strict=True,
            )
            connection.cursor().executemany(
                query,
                [
                    (
                        payload.chunk_id,
                        payload.document_id,
                        payload.version,
                        payload.chunk_index,
                        payload.filename,
                        payload.page,
                        payload.content_hash,
                        payload.source_url,
                        payload.text,
                        Vector(vector),
                    )
                    for payload, vector in batch
                ],
            )


def count_chunks(document_id: int, version: int | None = None) -> int:
    if version is None:
        query = sql.SQL("SELECT count(*) FROM {} WHERE document_id = %s").format(_table())
        params = (document_id,)
    else:
        query = sql.SQL(
            "SELECT count(*) FROM {} WHERE document_id = %s AND version = %s"
        ).format(_table())
        params = (document_id, version)
    with _connect() as connection:
        return connection.execute(query, params).fetchone()[0]


def delete_version(document_id: int, version: int) -> None:
    with _connect() as connection:
        connection.execute(
            sql.SQL("DELETE FROM {} WHERE document_id = %s AND version = %s").format(
                _table()
            ),
            (document_id, version),
        )


def delete_document(document_id: int) -> None:
    with _connect() as connection:
        connection.execute(
            sql.SQL("DELETE FROM {} WHERE document_id = %s").format(_table()),
            (document_id,),
        )


@dataclass(frozen=True)
class SearchHit:
    payload: ChunkPayload
    score: float


def search(
    vector: list[float],
    active_versions: list[tuple[int, int]],
    top_k: int,
) -> list[SearchHit]:
    """Return the best cosine matches among live (document_id, version) pairs."""
    if not active_versions:
        return []

    document_ids, versions = map(list, zip(*active_versions, strict=True))
    query = sql.SQL(
        "SELECT chunk_id, document_id, version, chunk_index, filename, page, "
        "content_hash, source_url, text, 1 - (embedding <=> %s) AS score "
        "FROM {} WHERE (document_id, version) IN ("
        "SELECT * FROM unnest(%s::integer[], %s::integer[])) "
        "ORDER BY embedding <=> %s LIMIT %s"
    ).format(_table())
    with _connect() as connection:
        connection.execute("SET LOCAL hnsw.iterative_scan = strict_order")
        rows = connection.execute(
            query, (Vector(vector), document_ids, versions, Vector(vector), top_k)
        ).fetchall()

    return [
        SearchHit(
            payload=ChunkPayload(
                chunk_id=row[0], document_id=row[1], version=row[2],
                chunk_index=row[3], filename=row[4], page=row[5],
                content_hash=row[6], source_url=row[7], text=row[8],
            ),
            score=float(row[9]),
        )
        for row in rows
    ]



def get_chunks(document_id: int) -> list[ChunkPayload]:
    with _connect() as connection:
        rows = connection.execute(
            sql.SQL(
                "SELECT chunk_id, document_id, version, chunk_index, filename, page, "
                "content_hash, source_url, text FROM {} WHERE document_id = %s "
                "ORDER BY chunk_index"
            ).format(_table()),
            (document_id,),
        ).fetchall()
    return [
        ChunkPayload(
            chunk_id=row[0], document_id=row[1], version=row[2],
            chunk_index=row[3], filename=row[4], page=row[5],
            content_hash=row[6], source_url=row[7], text=row[8],
        )
        for row in rows
    ]
