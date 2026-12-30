"""Deleting an account must remove every trace of that user, and nothing of anyone else's."""

from unittest.mock import Mock

import pytest

from app.api import db, jobs
from app.core.research_context import ResearchContext


@pytest.fixture
def temp_db(tmp_path, monkeypatch):
    monkeypatch.setattr(db, "DB_PATH", tmp_path / "jobs.db")
    monkeypatch.setattr(db, "REPORTS_DIR", tmp_path / "reports")
    monkeypatch.setattr(jobs, "REPORTS_DIR", tmp_path / "reports")
    monkeypatch.setattr(jobs, "RESEARCH_LOG_DIR", tmp_path / "logs")
    db.init_db()
    return db


def _user_tables(conn):
    """Every table with a user_id column, read from the database so that a table added later is covered too."""
    names = [row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")]
    columns = {name: conn.execute(f"PRAGMA table_info({name})").fetchall() for name in names}
    return {name: cols for name, cols in columns.items() if any(col[1] == "user_id" for col in cols)}


def _rows_per_table(conn, user_id):
    return {t: conn.execute(f"SELECT COUNT(*) FROM {t} WHERE user_id=?", (user_id,)).fetchone()[0] for t in _user_tables(conn)}


def test_no_table_keeps_a_deleted_users_rows(temp_db):
    leaving = temp_db.create_user("leaving@example.com", "h", "s")
    staying = temp_db.create_user("staying@example.com", "h", "s")
    with temp_db._connect() as conn:
        for table, columns in _user_tables(conn).items():
            if table == "users":
                continue
            for user_id in (leaving, staying):
                row = [user_id if name == "user_id" else 1 if kind in ("REAL", "INTEGER") else f"{user_id}-{name}"
                       for _, name, kind, *_ in columns]
                conn.execute(f"INSERT INTO {table} VALUES ({','.join('?' * len(row))})", row)
        assert len(_user_tables(conn)) > 10 and set(_rows_per_table(conn, leaving).values()) == {1}

    temp_db.delete_user_account(leaving)

    with temp_db._connect() as conn:
        assert {t: n for t, n in _rows_per_table(conn, leaving).items() if n} == {}
        assert set(_rows_per_table(conn, staying).values()) == {1}


@pytest.mark.parametrize("deleted_while_running", [True, False])
def test_a_report_that_finishes_after_deletion_leaves_no_pdf(temp_db, monkeypatch, deleted_while_running):
    user_id = temp_db.create_user("a@example.com", "h", "s")

    class Agent:
        def run(self, question):
            if deleted_while_running:
                temp_db.delete_user_account(user_id)
            context = ResearchContext(ticker="AAPL", question=question)
            context.report_data = {"ticker": "AAPL"}
            context.normalized_financials = None
            context.pdf_bytes = b"%PDF-1.4 fake pdf"
            return context

    monkeypatch.setattr(jobs, "get_llm_provider", Mock)
    job_id = temp_db.create_job("Should I invest in AAPL?", "hand_rolled", user_id)
    jobs._run_job(job_id, "Should I invest in AAPL?", "hand_rolled", Agent)

    assert (temp_db.REPORTS_DIR / f"{job_id}.pdf").exists() is not deleted_while_running
