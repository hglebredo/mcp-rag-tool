"""Persistencia de sesiones: upsert, lectura y estadísticas sin BD real."""

from __future__ import annotations

from contextlib import contextmanager

from sqlalchemy.dialects import postgresql

import db.session as db_session


class FakeSession:
    def __init__(self, rows=None, scalar=None, has_scalar=False):
        self.statements = []
        self.rows = rows or []
        self.scalar = scalar
        self.has_scalar = has_scalar

    def execute(self, statement):
        self.statements.append(statement)
        if self.has_scalar:
            return _ScalarResult(self.scalar)
        return _RowsResult(self.rows)


class _ScalarResult:
    def __init__(self, value):
        self.value = value

    def scalar_one(self):
        return self.value

    def scalar_one_or_none(self):
        return self.value


class _RowsResult:
    def __init__(self, rows):
        self.rows = rows

    def all(self):
        return self.rows

    def scalars(self):
        return self


def _patch(monkeypatch, session):
    @contextmanager
    def fake_scope(*args, **kwargs):
        yield session

    monkeypatch.setattr(db_session, "init_db", lambda *a, **k: None)
    monkeypatch.setattr(db_session, "session_scope", fake_scope)
    return session


class _Result:
    def __init__(self, rowcount=0):
        self.rowcount = rowcount


class _DeleteSession(FakeSession):
    def __init__(self):
        super().__init__()
        self.rowcount = 0

    def execute(self, statement):
        self.statements.append(statement)
        self.rowcount = 2
        return _Result(2)


def test_cache_purge_deletes_all(monkeypatch):
    session = _patch(monkeypatch, _DeleteSession())

    deleted = db_session.cache_purge()

    assert deleted == 2
    compiled = str(session.statements[0].compile(dialect=postgresql.dialect()))
    assert "DELETE FROM cache" in compiled


def test_cache_purge_with_prefix_filters(monkeypatch):
    session = _patch(monkeypatch, _DeleteSession())

    deleted = db_session.cache_purge(prefix="gen:")

    assert deleted == 2
    stmt = session.statements[0]
    where = stmt.whereclause
    assert where is not None
    compiled_where = str(where.compile(dialect=postgresql.dialect()))
    assert "LIKE" in compiled_where
    params = where.compile(dialect=postgresql.dialect()).params
    assert any("gen:" in str(v) for v in params.values())


def test_session_set_upserts_state(monkeypatch):
    session = _patch(monkeypatch, FakeSession())

    db_session.session_set("s1", [{"role": "user", "content": "hola"}])

    compiled = session.statements[0].compile(dialect=postgresql.dialect())
    sql = str(compiled)
    assert "INSERT INTO sessions" in sql
    assert "ON CONFLICT (session_id) DO UPDATE" in sql
    assert compiled.params["session_id"] == "s1"
    assert compiled.params["state"] == {
        "turns": [{"role": "user", "content": "hola"}]
    }


def test_session_get_returns_turns(monkeypatch):
    class Row:
        def __init__(self):
            self.state = {"turns": [{"role": "user", "content": "hola"}]}

    _patch(monkeypatch, FakeSession(scalar=Row(), has_scalar=True))

    assert db_session.session_get("s1") == [{"role": "user", "content": "hola"}]


def test_session_get_returns_none_when_missing(monkeypatch):
    _patch(monkeypatch, FakeSession(scalar=None, has_scalar=True))

    assert db_session.session_get("missing") is None


def test_session_stats_counts_sessions_and_turns(monkeypatch):
    class Row:
        def __init__(self, turns):
            self.state = {"turns": turns}

    class StatsSession(FakeSession):
        def execute(self, statement):
            self.statements.append(statement)
            if "count" in str(statement).lower():
                return _ScalarResult(2)
            return _RowsResult(
                [
                    Row([{"role": "user"}, {"role": "assistant"}]),
                    Row([{"role": "user"}]),
                ]
            )

    _patch(monkeypatch, StatsSession())

    assert db_session.session_stats() == {"active_sessions": 2, "total_turns": 3}
