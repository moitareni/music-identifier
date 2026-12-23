"""Índice local incremental em SQLite com FTS5 textual + fonético."""

from __future__ import annotations

import sqlite3
import time
from pathlib import Path

from music_identifier.domain.models import LyricDocument, SearchHit, SearchQuery, TrackIdentity
from music_identifier.domain.ports import LanguageProfile


class LocalLyricIndex:
    """Provedor de busca offline (<10ms) usando SQLite FTS5 sobre texto e Metaphone."""

    provider_name: str = "local_index"

    def __init__(self, db_path: str | Path = ":memory:") -> None:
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
            CREATE TABLE IF NOT EXISTS lyrics_docs (
                canonical_key TEXT PRIMARY KEY,
                artist TEXT NOT NULL,
                track TEXT NOT NULL,
                source TEXT NOT NULL,
                url TEXT,
                raw_lyrics TEXT NOT NULL,
                cleaned_text TEXT NOT NULL,
                phonetic_text TEXT NOT NULL,
                updated_at REAL NOT NULL
            )
            """
        )
        self._conn.execute(
            """
            CREATE VIRTUAL TABLE IF NOT EXISTS lyrics_fts USING fts5(
                canonical_key UNINDEXED,
                artist,
                track,
                cleaned_text,
                phonetic_text
            )
            """
        )
        self._conn.commit()

    def index_document(self, doc: LyricDocument, profile: LanguageProfile) -> None:
        """Insere ou atualiza um LyricDocument nos índices textual e fonético."""
        joined = "\n".join(doc.cleaned_lines) if doc.cleaned_lines else doc.raw_lyrics
        tokens = profile.normalize_tokens(joined)
        cleaned_text = " ".join(tokens)
        phonetic_text = " ".join(
            code for tok in tokens if (code := profile.phonetic_encode(tok))
        )
        key = doc.identity.canonical_key
        now = time.time()

        self._conn.execute(
            """
            INSERT INTO lyrics_docs (
                canonical_key, artist, track, source, url,
                raw_lyrics, cleaned_text, phonetic_text, updated_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(canonical_key) DO UPDATE SET
                artist = excluded.artist,
                track = excluded.track,
                source = excluded.source,
                url = excluded.url,
                raw_lyrics = excluded.raw_lyrics,
                cleaned_text = excluded.cleaned_text,
                phonetic_text = excluded.phonetic_text,
                updated_at = excluded.updated_at
            """,
            (
                key,
                doc.identity.artist,
                doc.identity.track,
                doc.source,
                doc.url,
                doc.raw_lyrics,
                cleaned_text,
                phonetic_text,
                now,
            ),
        )
        self._conn.execute("DELETE FROM lyrics_fts WHERE canonical_key = ?", (key,))
        self._conn.execute(
            """
            INSERT INTO lyrics_fts (canonical_key, artist, track, cleaned_text, phonetic_text)
            VALUES (?, ?, ?, ?, ?)
            """,
            (key, doc.identity.artist, doc.identity.track, cleaned_text, phonetic_text),
        )
        self._conn.commit()

    def get_document(self, canonical_key: str) -> LyricDocument | None:
        """Recupera um LyricDocument completo pelo canonical_key."""
        row = self._conn.execute(
            """
            SELECT artist, track, canonical_key, source, url, raw_lyrics
            FROM lyrics_docs
            WHERE canonical_key = ?
            """,
            (canonical_key,),
        ).fetchone()
        if row is None:
            return None
        artist, track, key, source, url, raw_lyrics = row
        lines = tuple(line.strip() for line in raw_lyrics.splitlines() if line.strip())
        return LyricDocument(
            identity=TrackIdentity(artist=artist, track=track, canonical_key=key),
            source=source,
            url=url,
            raw_lyrics=raw_lyrics,
            cleaned_lines=lines,
        )

    def _build_fts_expr(self, text: str, profile: LanguageProfile | None) -> str:
        raw_tokens = (
            profile.normalize_tokens(text)
            if profile is not None
            else [tok.strip('"\'.,!?;:') for tok in text.lower().split()]
        )
        terms: list[str] = []
        seen: set[str] = set()
        for tok in raw_tokens:
            if not tok.isalnum() or len(tok) < 2:
                continue
            if profile is not None and profile.is_stopword(tok):
                continue
            if tok not in seen:
                seen.add(tok)
                terms.append(f'cleaned_text:"{tok}"')
            if profile is not None:
                code = profile.phonetic_encode(tok)
                if code and len(code) >= 2 and code not in seen:
                    seen.add(code)
                    terms.append(f'phonetic_text:"{code}"')
        return " OR ".join(terms)

    def search(
        self,
        query: SearchQuery,
        max_results: int = 5,
        profile: LanguageProfile | None = None,
    ) -> list[SearchHit]:
        """Busca no índice FTS5 combinando termos lexicais e fonéticos via BM25."""
        expr = self._build_fts_expr(query.text, profile)
        if not expr:
            return []
        rows = self._conn.execute(
            """
            SELECT d.canonical_key, d.artist, d.track, d.url, d.source,
                   bm25(lyrics_fts) AS rank_score
            FROM lyrics_fts
            JOIN lyrics_docs d ON d.canonical_key = lyrics_fts.canonical_key
            WHERE lyrics_fts MATCH ?
            ORDER BY rank_score ASC
            LIMIT ?
            """,
            (expr, max_results),
        ).fetchall()
        hits: list[SearchHit] = []
        for idx, (key, artist, track, url, _source, _score) in enumerate(rows, start=1):
            hits.append(
                SearchHit(
                    provider=self.provider_name,
                    url=url or f"local://{key}",
                    title=f"{track} - {artist}",
                    artist=artist,
                    track=track,
                    rank=idx,
                )
            )
        return hits

    def count(self) -> int:
        row = self._conn.execute("SELECT COUNT(*) FROM lyrics_docs").fetchone()
        return int(row[0]) if row else 0

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> LocalLyricIndex:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
