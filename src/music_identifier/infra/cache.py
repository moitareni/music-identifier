"""Cache persistente SQLite com suporte a namespace e TTL."""

from __future__ import annotations

import json
import sqlite3
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any


class SQLiteCache:
    """Armazenamento chave-valor JSON persistente em SQLite."""

    def __init__(
        self,
        db_path: str | Path = ":memory:",
        clock: Callable[[], float] = time.time,
    ) -> None:
        self._clock = clock
        self._db_path = str(db_path)
        self._is_memory = self._db_path == ":memory:"
        if not self._is_memory:
            Path(self._db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self._db_path, check_same_thread=False)
        if not self._is_memory:
            self._conn.execute("PRAGMA journal_mode=WAL;")
        self._init_schema()

    def _init_schema(self) -> None:
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS kv_cache (
                namespace TEXT NOT NULL,
                key TEXT NOT NULL,
                payload TEXT NOT NULL,
                created_at REAL NOT NULL,
                expires_at REAL,
                PRIMARY KEY (namespace, key)
            )
            """
        )
        self._conn.commit()

    def get(self, namespace: str, key: str) -> Any | None:
        """Retorna o valor deserializado ou None se ausente/expirado."""
        row = self._conn.execute(
            "SELECT payload, expires_at FROM kv_cache WHERE namespace = ? AND key = ?",
            (namespace, key),
        ).fetchone()
        if row is None:
            return None
        payload, expires_at = row
        if expires_at is not None and self._clock() >= expires_at:
            self.delete(namespace, key)
            return None
        return json.loads(payload)

    def set(
        self,
        namespace: str,
        key: str,
        value: Any,
        ttl_seconds: float | None = None,
    ) -> None:
        """Grava ou atualiza um registro JSON com TTL opcional em segundos."""
        now = self._clock()
        expires_at = (now + ttl_seconds) if ttl_seconds is not None else None
        payload = json.dumps(value, ensure_ascii=False)
        self._conn.execute(
            """
            INSERT INTO kv_cache (namespace, key, payload, created_at, expires_at)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(namespace, key) DO UPDATE SET
                payload = excluded.payload,
                created_at = excluded.created_at,
                expires_at = excluded.expires_at
            """,
            (namespace, key, payload, now, expires_at),
        )
        self._conn.commit()

    def delete(self, namespace: str, key: str) -> bool:
        """Remove uma chave; retorna True se existia."""
        cursor = self._conn.execute(
            "DELETE FROM kv_cache WHERE namespace = ? AND key = ?",
            (namespace, key),
        )
        self._conn.commit()
        return cursor.rowcount > 0

    def clear(self, namespace: str | None = None) -> int:
        """Remove todas as entradas (ou apenas de um namespace)."""
        if namespace is None:
            cursor = self._conn.execute("DELETE FROM kv_cache")
        else:
            cursor = self._conn.execute("DELETE FROM kv_cache WHERE namespace = ?", (namespace,))
        self._conn.commit()
        return cursor.rowcount

    def stats(self) -> dict[str, int]:
        """Contagem de registros agrupada por namespace."""
        rows = self._conn.execute(
            "SELECT namespace, COUNT(*) FROM kv_cache GROUP BY namespace"
        ).fetchall()
        return {str(ns): int(count) for ns, count in rows}

    def close(self) -> None:
        """Fecha a conexão SQLite."""
        self._conn.close()

    def __enter__(self) -> SQLiteCache:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
