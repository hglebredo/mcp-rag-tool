"""Persistencia de sesiones y purga de caché sin BD real."""

from __future__ import annotations

from sqlalchemy.dialects import postgresql

import db.cache_repo as cache_repo
import db.session as db_session
from tests.fakes import FakeResult, FakeSession, install_fake_session


class _DeleteSession(FakeSession):
    def execute(self, statement):
        self.statements.append(statement)
        return FakeResult(rowcount=2)


def test_cache_purge_deletes_all(monkeypatch):
    session = install_fake_session(monkeypatch, _DeleteSession(), cache_repo)

    deleted = cache_repo.purge()

    assert deleted == 2
    compiled = str(session.statements[0].compile(dialect=postgresql.dialect()))
    assert "DELETE FROM cache" in compiled


def test_cache_purge_with_prefix_filters(monkeypatch):
    session = install_fake_session(monkeypatch, _DeleteSession(), cache_repo)

    deleted = cache_repo.purge(prefix="gen:")

    assert deleted == 2
    stmt = session.statements[0]
    where = stmt.whereclause
    assert where is not None
    compiled_where = str(where.compile(dialect=postgresql.dialect()))
    assert "LIKE" in compiled_where
    params = where.compile(dialect=postgresql.dialect()).params
    assert any("gen:" in str(v) for v in params.values())


def test_session_set_upserts_state(monkeypatch):
    session = install_fake_session(monkeypatch, FakeSession(), db_session)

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

    install_fake_session(
        monkeypatch, FakeSession(scalar=Row(), has_scalar=True), db_session
    )

    assert db_session.session_get("s1") == [{"role": "user", "content": "hola"}]


def test_session_get_returns_none_when_missing(monkeypatch):
    install_fake_session(
        monkeypatch, FakeSession(scalar=None, has_scalar=True), db_session
    )

    assert db_session.session_get("missing") is None


def test_session_stats_counts_sessions_and_turns(monkeypatch):
    class Row:
        def __init__(self, turns):
            self.state = {"turns": turns}

    class StatsSession(FakeSession):
        def execute(self, statement):
            self.statements.append(statement)
            if "count" in str(statement).lower():
                return FakeResult(scalar=2)
            return FakeResult(
                [
                    Row([{"role": "user"}, {"role": "assistant"}]),
                    Row([{"role": "user"}]),
                ]
            )

    install_fake_session(monkeypatch, StatsSession(), db_session)

    assert db_session.session_stats() == {"active_sessions": 2, "total_turns": 3}
