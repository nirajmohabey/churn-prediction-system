"""One failed query must not break the next one, and must not look like success."""
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "sql"))
import run_sql_analysis as runner


class Connection:
    """Behaves like Postgres: after an error, every query fails until a rollback."""

    def __init__(self, bad):
        self.bad, self.broken = bad, False

    def rollback(self):
        self.broken = False

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return False

    def read(self, query, _connection):
        if self.broken:
            raise RuntimeError("current transaction is aborted")
        if self.bad and self.bad in query:
            self.broken = True
            raise RuntimeError("function round does not exist")
        return pd.DataFrame({"value": [1]})


@pytest.mark.parametrize("bad, failed", [(None, 0), ("tenure_groups", 1), ("customers", 5)])
def test_failures_are_counted_and_contained(monkeypatch, tmp_path, capsys, bad, failed):
    connection = Connection(bad)
    monkeypatch.setattr(runner, "get_connection", lambda: connection)
    monkeypatch.setattr(runner.pd, "read_sql", connection.read)
    monkeypatch.setattr(runner.time, "sleep", lambda _: None)
    monkeypatch.setattr(runner, "__file__", str(tmp_path / "sql" / "run_sql_analysis.py"))
    assert runner.main() == failed
    assert len(list((tmp_path / "exports").glob("*.csv"))) == 5 - failed
    output = capsys.readouterr()
    assert ("Exports written" in output.out) == (failed == 0)
    assert ("queries failed" in output.err) == (failed > 0)
