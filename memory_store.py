import sqlite3
import time
import numpy as np


class MemoryStore:
    def __init__(self, db_path="memory.db"):
        self.conn = sqlite3.connect(db_path)
        self.conn.row_factory = sqlite3.Row
        self._create_table()

    def _create_table(self):
        self.conn.execute("""
            CREATE TABLE IF NOT EXISTS memories (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                text TEXT NOT NULL,
                embedding BLOB NOT NULL,
                created_at REAL NOT NULL,
                importance REAL NOT NULL DEFAULT 0.5
            )
        """)
        self.conn.commit()

    def add(self, text, embedding, importance=0.5):
        vec = np.asarray(embedding, dtype=np.float32)
        cur = self.conn.execute(
            "INSERT INTO memories (text, embedding, created_at, importance) VALUES (?, ?, ?, ?)",
            (text, vec.tobytes(), time.time(), importance),
        )
        self.conn.commit()
        return cur.lastrowid

    def get(self, memory_id):
        row = self.conn.execute(
            "SELECT * FROM memories WHERE id = ?", (memory_id,)
        ).fetchone()
        return self._row_to_dict(row) if row else None

    def all(self):
        rows = self.conn.execute("SELECT * FROM memories").fetchall()
        return [self._row_to_dict(r) for r in rows]

    def delete(self, memory_id):
        self.conn.execute("DELETE FROM memories WHERE id = ?", (memory_id,))
        self.conn.commit()

    def count(self):
        return self.conn.execute("SELECT COUNT(*) FROM memories").fetchone()[0]

    @staticmethod
    def _row_to_dict(row):
        return {
            "id": row["id"],
            "text": row["text"],
            "embedding": np.frombuffer(row["embedding"], dtype=np.float32),
            "created_at": row["created_at"],
            "importance": row["importance"],
        }