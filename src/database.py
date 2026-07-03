#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pgvector.psycopg import register_vector
from psycopg import Connection, connect

from .pipelines import DEFAULT_OLLAMA_EMBED_MODEL, EMBEDDING_DIM, get_pipeline_manager

MAX_EMBED_CHARS = int(os.getenv("MAX_EMBED_CHARS", "700"))
EMBED_CARD_BATCH_SIZE = int(os.getenv("EMBED_CARD_BATCH_SIZE", "32"))
EMBED_REQUEST_BATCH_SIZE = int(os.getenv("EMBED_REQUEST_BATCH_SIZE", "64"))
LOGGER = logging.getLogger("mtg.database")


def configure_logging() -> None:
    logging.basicConfig(
        level=os.getenv("LOG_LEVEL", "INFO").upper(),
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
    )


@dataclass
class OracleCardItem:
    id: str
    oracle_id: str
    name: str | None
    mana_cost: str | None
    type_line: str | None
    oracle_text: str | None
    power: str | None
    toughness: str | None
    colors: Any
    color_identity: Any
    keywords: Any
    legalities: Any
    prices: Any
    card_faces: Any
    set_code: str | None
    collector_number: str | None
    released_at: str | None
    raw_json: dict[str, Any]


@dataclass
class UniqueArtworkItem:
    id: str
    oracle_id: str | None
    name: str | None
    artist: str | None
    set_code: str | None
    collector_number: str | None
    image_uris: Any
    card_faces: Any
    released_at: str | None
    raw_json: dict[str, Any]


@dataclass
class RulingItem:
    oracle_id: str
    source: str | None
    published_at: str | None
    comment: str
    raw_json: dict[str, Any]


@dataclass
class CardEmbeddingItem:
    oracle_id: str
    oracle_text_embedding: list[float]
    rulings_comment_embedding: list[float]
    full_card_embedding: list[float]


def get_db() -> Connection:
    dsn = os.getenv("DATABASE_URL")
    if not dsn:
        raise RuntimeError("DATABASE_URL is required")
    return connect(dsn)


class DatabaseBuilder:
    def __init__(self, conn: Connection, embed_model: str = DEFAULT_OLLAMA_EMBED_MODEL) -> None:
        self.conn = conn
        self.embed_model = embed_model
        self._pipelines = None
        self._try_register_vector()

    def _get_pipelines(self):
        if self._pipelines is None:
            LOGGER.info("Initializing Ollama embedding client (model=%s)", self.embed_model)
            self._pipelines = get_pipeline_manager()
        return self._pipelines

    def _try_register_vector(self) -> None:
        try:
            register_vector(self.conn)
        except Exception:
            # vector extension may not exist yet; initialize_tables will create it.
            pass

    def initialize_tables(self) -> None:
        LOGGER.info("Initializing database tables and vector indexes...")
        ddl = f"""
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS oracle_cards (
  id TEXT PRIMARY KEY,
  oracle_id UUID NOT NULL,
  name TEXT,
  mana_cost TEXT,
  type_line TEXT,
  oracle_text TEXT,
  power TEXT,
  toughness TEXT,
  colors JSONB,
  color_identity JSONB,
  keywords JSONB,
  legalities JSONB,
  prices JSONB,
  card_faces JSONB,
  set_code TEXT,
  collector_number TEXT,
  released_at DATE,
  oracle_text_embedding vector({EMBEDDING_DIM}),
  raw_json JSONB NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_oracle_cards_oracle_id ON oracle_cards(oracle_id);
CREATE INDEX IF NOT EXISTS idx_oracle_cards_oracle_text_embedding
  ON oracle_cards USING ivfflat (oracle_text_embedding vector_cosine_ops) WITH (lists = 200);

CREATE TABLE IF NOT EXISTS unique_artwork (
  id TEXT PRIMARY KEY,
  oracle_id UUID,
  name TEXT,
  artist TEXT,
  set_code TEXT,
  collector_number TEXT,
  image_uris JSONB,
  card_faces JSONB,
  released_at DATE,
  raw_json JSONB NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_unique_artwork_oracle_id ON unique_artwork(oracle_id);

CREATE TABLE IF NOT EXISTS rulings (
  ruling_id BIGSERIAL PRIMARY KEY,
  oracle_id UUID NOT NULL,
  source TEXT,
  published_at DATE,
  comment TEXT NOT NULL,
  comment_embedding vector({EMBEDDING_DIM}),
  raw_json JSONB NOT NULL,
  UNIQUE (oracle_id, source, published_at, comment)
);
CREATE INDEX IF NOT EXISTS idx_rulings_oracle_id ON rulings(oracle_id);
CREATE INDEX IF NOT EXISTS idx_rulings_comment_embedding
  ON rulings USING ivfflat (comment_embedding vector_cosine_ops) WITH (lists = 200);

CREATE TABLE IF NOT EXISTS card_embeddings (
  oracle_id UUID PRIMARY KEY,
  oracle_text_embedding vector({EMBEDDING_DIM}) NOT NULL,
  rulings_comment_embedding vector({EMBEDDING_DIM}) NOT NULL,
  full_card_embedding vector({EMBEDDING_DIM}) NOT NULL,
  updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS idx_card_embeddings_oracle_text_embedding
  ON card_embeddings USING ivfflat (oracle_text_embedding vector_cosine_ops) WITH (lists = 200);
CREATE INDEX IF NOT EXISTS idx_card_embeddings_rulings_comment_embedding
  ON card_embeddings USING ivfflat (rulings_comment_embedding vector_cosine_ops) WITH (lists = 200);
CREATE INDEX IF NOT EXISTS idx_card_embeddings_full_card_embedding
  ON card_embeddings USING ivfflat (full_card_embedding vector_cosine_ops) WITH (lists = 200);
"""
        with self.conn.cursor() as cur:
            cur.execute(ddl)
        self.conn.commit()
        self._try_register_vector()
        LOGGER.info("Table/index initialization complete.")

    @staticmethod
    def _prepare_embed_text(text: str) -> str:
        clean = (text if text else " ").strip() or " "
        if len(clean) <= MAX_EMBED_CHARS:
            return clean
        return clean[: MAX_EMBED_CHARS - 3] + "..."

    def _embed_batch(self, texts: list[str]) -> list[list[float]]:
        return self._get_pipelines().embed_batch(texts, batch_size=EMBED_REQUEST_BATCH_SIZE)

    def _embed(self, text: str) -> list[float]:
        return self._embed_batch([text])[0]

    def _table_exists(self, table_name: str) -> bool:
        sql = """
SELECT EXISTS (
  SELECT 1
  FROM information_schema.tables
  WHERE table_schema = 'public' AND table_name = %s
)
"""
        with self.conn.cursor() as cur:
            cur.execute(sql, (table_name,))
            return bool(cur.fetchone()[0])

    def _table_count(self, table_name: str) -> int:
        with self.conn.cursor() as cur:
            cur.execute(f"SELECT COUNT(*) FROM {table_name}")
            return int(cur.fetchone()[0])

    @staticmethod
    def _json_or_none(value: Any) -> str | None:
        return json.dumps(value) if value is not None else None

    def ingest_oracle_cards(self, path: str) -> None:
        LOGGER.info("Ingesting oracle cards from %s", path)
        sql = """
INSERT INTO oracle_cards (
  id, oracle_id, name, mana_cost, type_line, oracle_text, power, toughness,
  colors, color_identity, keywords, legalities, prices, card_faces,
  set_code, collector_number, released_at, raw_json
) VALUES (
  %(id)s, %(oracle_id)s, %(name)s, %(mana_cost)s, %(type_line)s, %(oracle_text)s, %(power)s, %(toughness)s,
  %(colors)s::jsonb, %(color_identity)s::jsonb, %(keywords)s::jsonb, %(legalities)s::jsonb, %(prices)s::jsonb, %(card_faces)s::jsonb,
  %(set_code)s, %(collector_number)s, %(released_at)s, %(raw_json)s::jsonb
)
ON CONFLICT (id) DO UPDATE SET
  oracle_id = EXCLUDED.oracle_id,
  name = EXCLUDED.name,
  mana_cost = EXCLUDED.mana_cost,
  type_line = EXCLUDED.type_line,
  oracle_text = EXCLUDED.oracle_text,
  power = EXCLUDED.power,
  toughness = EXCLUDED.toughness,
  colors = EXCLUDED.colors,
  color_identity = EXCLUDED.color_identity,
  keywords = EXCLUDED.keywords,
  legalities = EXCLUDED.legalities,
  prices = EXCLUDED.prices,
  card_faces = EXCLUDED.card_faces,
  set_code = EXCLUDED.set_code,
  collector_number = EXCLUDED.collector_number,
  released_at = EXCLUDED.released_at,
  raw_json = EXCLUDED.raw_json
"""
        rows = 0
        with self.conn.cursor() as cur, open(path, "r", encoding="utf-8") as f:
            for line in f:
                obj = json.loads(line)
                card = OracleCardItem(
                    id=obj.get("id"),
                    oracle_id=obj.get("oracle_id"),
                    name=obj.get("name"),
                    mana_cost=obj.get("mana_cost"),
                    type_line=obj.get("type_line"),
                    oracle_text=obj.get("oracle_text"),
                    power=obj.get("power"),
                    toughness=obj.get("toughness"),
                    colors=obj.get("colors"),
                    color_identity=obj.get("color_identity"),
                    keywords=obj.get("keywords"),
                    legalities=obj.get("legalities"),
                    prices=obj.get("prices"),
                    card_faces=obj.get("card_faces"),
                    set_code=obj.get("set"),
                    collector_number=obj.get("collector_number"),
                    released_at=obj.get("released_at"),
                    raw_json=obj,
                )
                cur.execute(
                    sql,
                    {
                        "id": card.id,
                        "oracle_id": card.oracle_id,
                        "name": card.name,
                        "mana_cost": card.mana_cost,
                        "type_line": card.type_line,
                        "oracle_text": card.oracle_text,
                        "power": card.power,
                        "toughness": card.toughness,
                        "colors": self._json_or_none(card.colors),
                        "color_identity": self._json_or_none(card.color_identity),
                        "keywords": self._json_or_none(card.keywords),
                        "legalities": self._json_or_none(card.legalities),
                        "prices": self._json_or_none(card.prices),
                        "card_faces": self._json_or_none(card.card_faces),
                        "set_code": card.set_code,
                        "collector_number": card.collector_number,
                        "released_at": card.released_at,
                        "raw_json": json.dumps(card.raw_json),
                    },
                )
                rows += 1
                if rows % 2000 == 0:
                    self.conn.commit()
                    LOGGER.info("oracle_cards rows processed: %s", rows)
        self.conn.commit()
        LOGGER.info("oracle_cards ingestion complete: %s rows", rows)

    def ingest_unique_artwork(self, path: str) -> None:
        LOGGER.info("Ingesting unique artwork from %s", path)
        sql = """
INSERT INTO unique_artwork (
  id, oracle_id, name, artist, set_code, collector_number,
  image_uris, card_faces, released_at, raw_json
) VALUES (
  %(id)s, %(oracle_id)s, %(name)s, %(artist)s, %(set_code)s, %(collector_number)s,
  %(image_uris)s::jsonb, %(card_faces)s::jsonb, %(released_at)s, %(raw_json)s::jsonb
)
ON CONFLICT (id) DO UPDATE SET
  oracle_id = EXCLUDED.oracle_id,
  name = EXCLUDED.name,
  artist = EXCLUDED.artist,
  set_code = EXCLUDED.set_code,
  collector_number = EXCLUDED.collector_number,
  image_uris = EXCLUDED.image_uris,
  card_faces = EXCLUDED.card_faces,
  released_at = EXCLUDED.released_at,
  raw_json = EXCLUDED.raw_json
"""
        rows = 0
        with self.conn.cursor() as cur, open(path, "r", encoding="utf-8") as f:
            for line in f:
                obj = json.loads(line)
                artwork = UniqueArtworkItem(
                    id=obj.get("id"),
                    oracle_id=obj.get("oracle_id"),
                    name=obj.get("name"),
                    artist=obj.get("artist"),
                    set_code=obj.get("set"),
                    collector_number=obj.get("collector_number"),
                    image_uris=obj.get("image_uris"),
                    card_faces=obj.get("card_faces"),
                    released_at=obj.get("released_at"),
                    raw_json=obj,
                )
                cur.execute(
                    sql,
                    {
                        "id": artwork.id,
                        "oracle_id": artwork.oracle_id,
                        "name": artwork.name,
                        "artist": artwork.artist,
                        "set_code": artwork.set_code,
                        "collector_number": artwork.collector_number,
                        "image_uris": self._json_or_none(artwork.image_uris),
                        "card_faces": self._json_or_none(artwork.card_faces),
                        "released_at": artwork.released_at,
                        "raw_json": json.dumps(artwork.raw_json),
                    },
                )
                rows += 1
                if rows % 2000 == 0:
                    self.conn.commit()
                    LOGGER.info("unique_artwork rows processed: %s", rows)
        self.conn.commit()
        LOGGER.info("unique_artwork ingestion complete: %s rows", rows)

    def ingest_rulings(self, path: str) -> None:
        LOGGER.info("Ingesting rulings from %s", path)
        sql = """
INSERT INTO rulings (oracle_id, source, published_at, comment, raw_json)
VALUES (%(oracle_id)s, %(source)s, %(published_at)s, %(comment)s, %(raw_json)s::jsonb)
ON CONFLICT (oracle_id, source, published_at, comment) DO UPDATE SET
  raw_json = EXCLUDED.raw_json
"""
        rows = 0
        with self.conn.cursor() as cur, open(path, "r", encoding="utf-8") as f:
            for line in f:
                obj = json.loads(line)
                ruling = RulingItem(
                    oracle_id=obj.get("oracle_id"),
                    source=obj.get("source"),
                    published_at=obj.get("published_at"),
                    comment=obj.get("comment"),
                    raw_json=obj,
                )
                cur.execute(
                    sql,
                    {
                        "oracle_id": ruling.oracle_id,
                        "source": ruling.source,
                        "published_at": ruling.published_at,
                        "comment": ruling.comment,
                        "raw_json": json.dumps(ruling.raw_json),
                    },
                )
                rows += 1
                if rows % 5000 == 0:
                    self.conn.commit()
                    LOGGER.info("rulings rows processed: %s", rows)
        self.conn.commit()
        LOGGER.info("rulings ingestion complete: %s rows", rows)

    def _prepare_rulings_blob(self, ruling_comments: list[str]) -> str:
        if not ruling_comments:
            return " "
        return self._prepare_embed_text("\n".join(ruling_comments))

    def _build_full_card_text(self, card: dict[str, Any]) -> str:
        # Full-card embedding is card-only; rulings are excluded to stay within context limits.
        assembled = "\n".join(
            [
                f"Name: {card.get('name') or ''}",
                f"Mana Cost: {card.get('mana_cost') or ''}",
                f"Type: {card.get('type_line') or ''}",
                f"Colors: {', '.join(card.get('colors') or [])}",
                f"Color Identity: {', '.join(card.get('color_identity') or [])}",
                f"Keywords: {', '.join(card.get('keywords') or [])}",
                f"Power/Toughness: {card.get('power') or ''}/{card.get('toughness') or ''}",
                f"Oracle Text: {card.get('oracle_text') or ''}",
            ]
        )
        return self._prepare_embed_text(assembled)

    def build_embeddings(self, limit: int | None = None, only_missing: bool = False) -> None:
        LOGGER.info("Building embeddings (only_missing=%s, limit=%s)...", only_missing, limit)
        query = """
SELECT
  oc.oracle_id::text,
  jsonb_build_object(
    'name', oc.name,
    'mana_cost', oc.mana_cost,
    'type_line', oc.type_line,
    'colors', oc.colors,
    'color_identity', oc.color_identity,
    'keywords', oc.keywords,
    'power', oc.power,
    'toughness', oc.toughness,
    'oracle_text', oc.oracle_text
  ) AS card_json,
  COALESCE((
    SELECT jsonb_agg(r.comment ORDER BY r.published_at, r.ruling_id)
    FROM rulings r
    WHERE r.oracle_id = oc.oracle_id
  ), '[]'::jsonb) AS ruling_comments
FROM (
  SELECT DISTINCT ON (oracle_id) *
  FROM oracle_cards
  ORDER BY oracle_id, released_at DESC NULLS LAST, id
) oc
"""
        if only_missing:
            query += """
WHERE NOT EXISTS (
  SELECT 1
  FROM card_embeddings ce
  WHERE ce.oracle_id = oc.oracle_id
)
"""
        query += """
ORDER BY oc.oracle_id
"""
        if limit is not None:
            query += f" LIMIT {int(limit)}"

        upsert_oracle_embedding = """
UPDATE oracle_cards
SET oracle_text_embedding = %s
WHERE oracle_id = %s::uuid
"""
        update_rulings_embedding = """
UPDATE rulings
SET comment_embedding = %s
WHERE oracle_id = %s::uuid
"""
        upsert_final = """
INSERT INTO card_embeddings (
  oracle_id, oracle_text_embedding, rulings_comment_embedding, full_card_embedding, updated_at
) VALUES (%s::uuid, %s, %s, %s, NOW())
ON CONFLICT (oracle_id) DO UPDATE SET
  oracle_text_embedding = EXCLUDED.oracle_text_embedding,
  rulings_comment_embedding = EXCLUDED.rulings_comment_embedding,
  full_card_embedding = EXCLUDED.full_card_embedding,
  updated_at = NOW()
"""
        processed = 0
        failed = 0
        with self.conn.cursor() as cur:
            cur.execute(query)
            rows = cur.fetchall()
            LOGGER.info("Embedding build queue size: %s cards", len(rows))

            for batch_start in range(0, len(rows), EMBED_CARD_BATCH_SIZE):
                batch = rows[batch_start : batch_start + EMBED_CARD_BATCH_SIZE]
                oracle_ids: list[str] = []
                oracle_texts: list[str] = []
                rulings_blobs: list[str] = []
                full_texts: list[str] = []

                for oracle_id, card_json, ruling_comments_json in batch:
                    card_data = card_json if isinstance(card_json, dict) else {}
                    ruling_comments = ruling_comments_json if isinstance(ruling_comments_json, list) else []
                    oracle_ids.append(oracle_id)
                    oracle_texts.append(self._prepare_embed_text(card_data.get("oracle_text") or " "))
                    rulings_blobs.append(self._prepare_rulings_blob(ruling_comments))
                    full_texts.append(self._build_full_card_text(card_data))

                try:
                    LOGGER.info(
                        "Batch embedding card group %s-%s (%s cards)",
                        batch_start + 1,
                        batch_start + len(batch),
                        len(batch),
                    )
                    oracle_vecs = self._embed_batch(oracle_texts)
                    rulings_vecs = self._embed_batch(rulings_blobs)
                    full_vecs = self._embed_batch(full_texts)
                except Exception as exc:
                    failed += len(batch)
                    LOGGER.error(
                        "Batch embedding failed for cards %s-%s: %s",
                        batch_start + 1,
                        batch_start + len(batch),
                        exc,
                    )
                    continue

                for oracle_id, oracle_vec, rulings_vec, full_vec in zip(
                    oracle_ids, oracle_vecs, rulings_vecs, full_vecs, strict=True
                ):
                    item = CardEmbeddingItem(
                        oracle_id=oracle_id,
                        oracle_text_embedding=oracle_vec,
                        rulings_comment_embedding=rulings_vec,
                        full_card_embedding=full_vec,
                    )
                    cur.execute(upsert_oracle_embedding, (item.oracle_text_embedding, item.oracle_id))
                    cur.execute(update_rulings_embedding, (item.rulings_comment_embedding, item.oracle_id))
                    cur.execute(
                        upsert_final,
                        (
                            item.oracle_id,
                            item.oracle_text_embedding,
                            item.rulings_comment_embedding,
                            item.full_card_embedding,
                        ),
                    )
                    processed += 1

                self.conn.commit()
                LOGGER.info("embedding rows processed: %s (failed=%s)", processed, failed)

        self.conn.commit()
        LOGGER.info("Embeddings build complete: processed=%s failed=%s", processed, failed)

    def build_all(
        self,
        oracle_cards_path: str,
        unique_artwork_path: str,
        rulings_path: str,
        embedding_limit: int | None = None,
    ) -> None:
        LOGGER.info("Running full build_all pipeline...")
        self.initialize_tables()
        self.ingest_oracle_cards(oracle_cards_path)
        self.ingest_unique_artwork(unique_artwork_path)
        self.ingest_rulings(rulings_path)
        self.build_embeddings(limit=embedding_limit)
        LOGGER.info("build_all pipeline complete.")

    def bootstrap_from_data_mount(
        self,
        data_dir: str = "/data",
        oracle_cards_file: str = "oracle-cards-20260701210246.jsonl",
        unique_artwork_file: str = "unique-artwork-20260701210420.jsonl",
        rulings_file: str = "rulings-20260701210038.jsonl",
        embedding_limit: int | None = None,
    ) -> None:
        """
        Docker bootstrap sequence:
        1) Ensure tables/indexes exist.
        2) If base tables are empty, ingest JSONL from mounted /data.
        3) Build missing card_embeddings rows by combining oracle_text + rulings comment context.
        4) Upsert all generated vectors.
        """
        self.initialize_tables()

        oracle_cards_path = str(Path(data_dir) / oracle_cards_file)
        unique_artwork_path = str(Path(data_dir) / unique_artwork_file)
        rulings_path = str(Path(data_dir) / rulings_file)

        table_requirements = ("oracle_cards", "unique_artwork", "rulings", "card_embeddings")
        for table_name in table_requirements:
            if not self._table_exists(table_name):
                raise RuntimeError(f"Required table missing after initialization: {table_name}")

        oracle_count = self._table_count("oracle_cards")
        artwork_count = self._table_count("unique_artwork")
        rulings_count = self._table_count("rulings")
        current_embedding_count = self._table_count("card_embeddings")
        LOGGER.info(
            "Current row counts: oracle_cards=%s unique_artwork=%s rulings=%s card_embeddings=%s",
            oracle_count,
            artwork_count,
            rulings_count,
            current_embedding_count,
        )

        if oracle_count == 0:
            if not Path(oracle_cards_path).exists():
                raise FileNotFoundError(f"Missing mounted file: {oracle_cards_path}")
            self.ingest_oracle_cards(oracle_cards_path)
        else:
            LOGGER.info("oracle_cards already populated; skipping ingest.")

        if artwork_count == 0:
            if not Path(unique_artwork_path).exists():
                raise FileNotFoundError(f"Missing mounted file: {unique_artwork_path}")
            self.ingest_unique_artwork(unique_artwork_path)
        else:
            LOGGER.info("unique_artwork already populated; skipping ingest.")

        if rulings_count == 0:
            if not Path(rulings_path).exists():
                raise FileNotFoundError(f"Missing mounted file: {rulings_path}")
            self.ingest_rulings(rulings_path)
        else:
            LOGGER.info("rulings already populated; skipping ingest.")

        with self.conn.cursor() as cur:
            cur.execute("SELECT COUNT(DISTINCT oracle_id) FROM oracle_cards")
            oracle_distinct = int(cur.fetchone()[0])
        current_embedding_count = self._table_count("card_embeddings")
        if current_embedding_count < oracle_distinct:
            LOGGER.info(
                "card_embeddings incomplete (%s/%s); building missing rows.",
                current_embedding_count,
                oracle_distinct,
            )
            self.build_embeddings(limit=embedding_limit, only_missing=True)
        else:
            LOGGER.info("card_embeddings already complete; skipping embedding build.")

    def query_similar_cards(self, query_vector: list[float], limit: int = 8) -> list[dict[str, Any]]:
        sql = """
SELECT
  oc.oracle_id::text,
  oc.name,
  oc.type_line,
  oc.oracle_text,
  (
    SELECT string_agg(r.comment, E'\n' ORDER BY r.published_at, r.ruling_id)
    FROM rulings r
    WHERE r.oracle_id = oc.oracle_id
  ) AS rulings_text,
  (ce.full_card_embedding <=> %s) AS distance
FROM card_embeddings ce
JOIN (
  SELECT DISTINCT ON (oracle_id) *
  FROM oracle_cards
  ORDER BY oracle_id, released_at DESC NULLS LAST, id
) oc ON oc.oracle_id = ce.oracle_id
ORDER BY ce.full_card_embedding <=> %s
LIMIT %s
"""
        with self.conn.cursor() as cur:
            cur.execute(sql, (query_vector, query_vector, limit))
            rows = cur.fetchall()
        return [
            {
                "oracle_id": oracle_id,
                "name": name,
                "type_line": type_line,
                "oracle_text": oracle_text or "",
                "rulings": rulings_text or "",
                "distance": float(distance),
            }
            for oracle_id, name, type_line, oracle_text, rulings_text, distance in rows
        ]

    def query_cards_by_name(self, name: str, limit: int = 4) -> list[dict[str, Any]]:
        sql = """
SELECT
  oc.oracle_id::text,
  oc.name,
  oc.type_line,
  oc.oracle_text,
  (
    SELECT string_agg(r.comment, E'\n' ORDER BY r.published_at, r.ruling_id)
    FROM rulings r
    WHERE r.oracle_id = oc.oracle_id
  ) AS rulings_text
FROM (
  SELECT DISTINCT ON (oracle_id) *
  FROM oracle_cards
  WHERE LOWER(name) = LOWER(%s) OR name ILIKE %s
  ORDER BY oracle_id, released_at DESC NULLS LAST, id
) oc
LIMIT %s
"""
        pattern = f"%{name}%"
        with self.conn.cursor() as cur:
            cur.execute(sql, (name, pattern, limit))
            rows = cur.fetchall()
        return [
            {
                "oracle_id": oracle_id,
                "name": card_name,
                "type_line": type_line,
                "oracle_text": oracle_text or "",
                "rulings": rulings_text or "",
                "distance": 0.0,
            }
            for oracle_id, card_name, type_line, oracle_text, rulings_text in rows
        ]

    def query_embeddings_by_terms(
        self,
        terms: list[str],
        embed_fn: Any,
        limit_per_term: int = 4,
    ) -> list[dict[str, Any]]:
        seen: set[str] = set()
        merged: list[dict[str, Any]] = []
        for raw_term in terms:
            term = str(raw_term).strip()
            if not term:
                continue
            LOGGER.info("RAG query for candidate term: %s", term)

            for hit in self.query_cards_by_name(term, limit=2):
                if hit["oracle_id"] not in seen:
                    seen.add(hit["oracle_id"])
                    merged.append(hit)

            vector = embed_fn(term)
            for hit in self.query_similar_cards(vector, limit=limit_per_term):
                if hit["oracle_id"] not in seen:
                    seen.add(hit["oracle_id"])
                    merged.append(hit)
        LOGGER.info("RAG merged %s unique chunks from %s terms", len(merged), len(terms))
        return merged


def main() -> None:
    configure_logging()
    parser = argparse.ArgumentParser(description="Database bootstrap/build for MTG app")
    sub = parser.add_subparsers(dest="cmd", required=True)

    bootstrap = sub.add_parser("bootstrap", help="Bootstrap from mounted /data")
    bootstrap.add_argument("--data-dir", default=os.getenv("DATA_DIR", "/data"))
    bootstrap.add_argument("--oracle-cards-file", default=os.getenv("ORACLE_CARDS_FILE", "oracle-cards-20260701210246.jsonl"))
    bootstrap.add_argument(
        "--unique-artwork-file", default=os.getenv("UNIQUE_ARTWORK_FILE", "unique-artwork-20260701210420.jsonl")
    )
    bootstrap.add_argument("--rulings-file", default=os.getenv("RULINGS_FILE", "rulings-20260701210038.jsonl"))
    bootstrap.add_argument("--embedding-limit", type=int, default=None)

    args = parser.parse_args()
    conn = get_db()
    try:
        db = DatabaseBuilder(conn)
        if args.cmd == "bootstrap":
            db.bootstrap_from_data_mount(
                data_dir=args.data_dir,
                oracle_cards_file=args.oracle_cards_file,
                unique_artwork_file=args.unique_artwork_file,
                rulings_file=args.rulings_file,
                embedding_limit=args.embedding_limit,
            )
    finally:
        conn.close()


if __name__ == "__main__":
    main()

