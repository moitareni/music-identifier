"""Testes unitários para SQLiteCache."""

from __future__ import annotations

from pathlib import Path

from music_identifier.infra.cache import SQLiteCache


def test_cache_set_get_delete_and_stats(tmp_path: Path) -> None:
    db_file = tmp_path / "nested" / "cache.db"
    with SQLiteCache(db_file) as cache:
        assert cache.get("serp", "missing") is None
        cache.set("serp", "q1", {"hits": ["a", "b"]})
        cache.set("lyrics", "id1", "eu quero sentir")
        assert cache.get("serp", "q1") == {"hits": ["a", "b"]}
        assert cache.stats() == {"lyrics": 1, "serp": 1}
        assert cache.delete("serp", "q1") is True
        assert cache.delete("serp", "q1") is False
        assert cache.clear("lyrics") == 1
        assert cache.stats() == {}
    assert db_file.exists()


def test_cache_ttl_expiration() -> None:
    now = [100.0]

    def fake_clock() -> float:
        return now[0]

    with SQLiteCache(":memory:", clock=fake_clock) as cache:
        cache.set("serp", "k", [1, 2, 3], ttl_seconds=10.0)
        assert cache.get("serp", "k") == [1, 2, 3]
        now[0] = 109.9
        assert cache.get("serp", "k") == [1, 2, 3]
        now[0] = 110.0
        assert cache.get("serp", "k") is None
        assert cache.stats() == {}
