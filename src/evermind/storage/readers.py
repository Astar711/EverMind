"""Independent query-only connections for concurrent search tools."""

import sqlite3
from contextlib import closing
from pathlib import Path


def read_index(path, query, options):
    from evermind.knowledge.retrieval import search

    with closing(sqlite3.connect(Path(path).as_uri() + "?mode=ro", uri=True, timeout=5)) as conn:
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA query_only=ON")
        return search(conn, query, **options)
