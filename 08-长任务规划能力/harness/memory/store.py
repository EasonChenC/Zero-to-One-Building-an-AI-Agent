"""本章工作区的 SQLite 记忆库。一个 session_messages 行保存一轮完整消息。"""

from __future__ import annotations

import json
import re
import sqlite3
from contextlib import closing, contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile

from langchain_core.messages import BaseMessage, messages_from_dict, messages_to_dict


def _terms(text: str, *, indexing: bool = False) -> list[str]:
    """英文按词；中文在建索引时保存单字与相邻双字，长查询按双字匹配。"""
    terms = []
    for word in re.findall(r"[\u3400-\u9fff]+|[^\W_\u3400-\u9fff]+", text.casefold()):
        if "\u3400" <= word[0] <= "\u9fff":
            if indexing or len(word) == 1:
                terms.extend(word)
            terms.extend(word[i:i + 2] for i in range(len(word) - 1))
        else:
            terms.append(word)
    return list(dict.fromkeys(terms))


class MemoryManager:
    def __init__(self, project_dir: Path):
        directory = project_dir / ".memory"
        directory.mkdir(exist_ok=True)
        self.path = directory / "memory.sqlite3"
        self.export_path = project_dir / "MEMORY.md"
        with self.connect() as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS session_messages (
                    id INTEGER PRIMARY KEY, session_id TEXT NOT NULL, messages TEXT NOT NULL,
                    recorded_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP, processed INTEGER NOT NULL);
                CREATE INDEX IF NOT EXISTS session_history ON session_messages(session_id, id);
                CREATE TABLE IF NOT EXISTS facts (
                    id INTEGER PRIMARY KEY, content TEXT UNIQUE NOT NULL, source TEXT NOT NULL,
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP);
                CREATE TABLE IF NOT EXISTS episodes (
                    id INTEGER PRIMARY KEY, content TEXT NOT NULL, source TEXT NOT NULL,
                    occurred_at TEXT NOT NULL);
                CREATE VIRTUAL TABLE IF NOT EXISTS facts_fts USING fts5(terms);
                CREATE VIRTUAL TABLE IF NOT EXISTS episodes_fts USING fts5(terms);
            """)

    @contextmanager
    def connect(self):
        with closing(sqlite3.connect(self.path, timeout=10)) as db, db:
            db.row_factory = sqlite3.Row
            yield db

    def recent(self, session_id: str, limit: int = 6) -> list[BaseMessage]:
        with self.connect() as db:
            rows = db.execute(
                "SELECT messages FROM session_messages WHERE session_id=? ORDER BY id DESC LIMIT ?",
                (session_id, limit),
            ).fetchall()
        return [msg for row in reversed(rows) for msg in messages_from_dict(json.loads(row[0]))]

    def append_turn(self, session_id: str, messages: list[BaseMessage], *, completed: bool):
        with self.connect() as db:
            return db.execute("INSERT INTO session_messages(session_id, messages, processed) VALUES (?,?,?)",
                              (session_id, json.dumps(messages_to_dict(messages), ensure_ascii=False), int(not completed))).lastrowid

    @staticmethod
    def _insert_fact(db, content: str, source: str):
        row = db.execute("INSERT INTO facts(content, source) VALUES (?,?) ON CONFLICT(content) DO NOTHING RETURNING id",
                         (content, source)).fetchone()
        if row:
            db.execute("INSERT INTO facts_fts(rowid, terms) VALUES (?,?)",
                       (row[0], " ".join(_terms(content, indexing=True))))

    def save_note(self, content: str) -> str:
        """保存一条用户明确要求记住或以后可复用的稳定事实、偏好。"""
        content = content.strip()
        if not content:
            raise ValueError("记忆内容不能为空。")
        with self.connect() as db:
            self._insert_fact(db, content, "save_note")
        return "已记住：" + content

    def search(self, query: str) -> str:
        terms = _terms(query)[:48]
        if not terms:
            return ""
        match = " OR ".join(f'"{term}"' for term in terms)
        lines = []
        with self.connect() as db:
            for table, label, timestamp in (("facts", "事实", "created_at"), ("episodes", "事件", "occurred_at")):
                rows = db.execute(f"""
                    SELECT m.content, m.{timestamp} FROM {table}_fts JOIN {table} AS m ON m.id={table}_fts.rowid
                    WHERE {table}_fts MATCH ? ORDER BY rank, m.id DESC LIMIT 3
                """, (match,))
                lines.extend(f"[{label} {row[1]}] {row[0][:360]}" for row in rows)
        return "\n".join(lines)[:2400]

    def pending(self, session_id: str, count: int):
        with self.connect() as db:
            return db.execute("""
                SELECT id, messages, recorded_at FROM session_messages
                WHERE session_id=? AND processed=0 ORDER BY id LIMIT ?
            """, (session_id, count)).fetchall()

    def consolidate(self, session_id, rows, facts, episode, occurred_at):
        ids = [row["id"] for row in rows]
        source = f"{session_id}（对话 {ids[0]}–{ids[-1]}）"
        with self.connect() as db:
            marks = ",".join("?" for _ in ids)
            updated = db.execute(f"UPDATE session_messages SET processed=1 WHERE processed=0 AND id IN ({marks})", ids)
            if updated.rowcount != len(ids):
                db.rollback()  # 另一进程已处理此批次中的消息。
                return
            for fact in facts:
                self._insert_fact(db, fact, source)
            if episode:
                row = db.execute("INSERT INTO episodes(content, source, occurred_at) VALUES (?,?,?) RETURNING id",
                                 (episode, source, occurred_at)).fetchone()
                db.execute("INSERT INTO episodes_fts(rowid, terms) VALUES (?,?)",
                           (row[0], " ".join(_terms(episode, indexing=True))))

    def export(self):
        """从同一份快照生成可读副本，避免并发导出时旧版本覆盖新内容。"""
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            lines = ["# 项目记忆", "", "## 事实与偏好", ""]
            for row in db.execute("SELECT content, source FROM facts ORDER BY id"):
                lines.append(f"- {row[0]}（来源：{row[1]}）")
            lines.extend(["", "## 事件", ""])
            for row in db.execute("SELECT occurred_at, content, source FROM episodes ORDER BY id"):
                lines.append(f"- {row[0]} · {row[1]}（来源：{row[2]}）")
            tmp = NamedTemporaryFile(dir=self.export_path.parent, encoding="utf-8", mode="w", delete=False)
            path = Path(tmp.name)
            try:
                with tmp:
                    tmp.write("\n".join(lines) + "\n")
                path.replace(self.export_path)
            finally:
                path.unlink(missing_ok=True)
