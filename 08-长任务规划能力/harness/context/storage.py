"""在现有会话数据库保存工具正文与摘要游标，JSONL 快照用于追溯。"""

from __future__ import annotations

import json
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from uuid import uuid4

from langchain_core.messages import BaseMessage, message_to_dict, messages_from_dict

from ..memory.store import MemoryManager


@dataclass
class ContextRun:
    session_id: str
    history: list[BaseMessage] = field(default_factory=list)
    # (消息列表的结束下标, SQLite 任务行 ID, 此行在恢复时跳过的前缀长度)
    rows: list[tuple[int, int, int]] = field(default_factory=list)
    summary: str = ""
    covered: int = 0
    last_row: int = 0
    checkpoint: tuple[int, int] = (0, 0)
    plan_note: str = ""


class ContextStorage:
    def __init__(self, memory: MemoryManager):
        self.memory = memory
        self.transcripts = memory.path.parent.parent / ".transcripts"
        self._session = ContextVar("context_session")
        self._page_limit = ContextVar("context_page_limit", default=4000)
        with memory.connect() as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS context_outputs (
                    id TEXT PRIMARY KEY, session_id TEXT NOT NULL, body TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS context_checkpoints (
                    session_id TEXT PRIMARY KEY, row_id INTEGER NOT NULL,
                    message_offset INTEGER NOT NULL, summary TEXT NOT NULL);
            """)

    @contextmanager
    def session(self, session_id, page_limit=4000):
        token = self._session.set(session_id)
        page_token = self._page_limit.set(page_limit)
        try:
            yield
        finally:
            self._page_limit.reset(page_token)
            self._session.reset(token)

    def save_output(self, session_id: str, text: str) -> str:
        result_id = uuid4().hex
        with self.memory.connect() as db:
            db.execute("INSERT INTO context_outputs VALUES (?, ?, ?)", (result_id, session_id, text))
        return result_id

    def read_tool_result(self, result_id: str, offset: int = 0, limit: int = 2000) -> str:
        """按编号和字符偏移读取正文。页长随预算调整，续读同一编号时将 offset 设为返回范围的结束位置。"""
        if offset < 0 or not 1 <= limit <= 4000:
            raise ValueError("offset 须非负，limit 范围为 1 到 4000。")
        limit = min(limit, self._page_limit.get())
        with self.memory.connect() as db:
            row = db.execute("""
                SELECT CASE WHEN instr(body, char(0)) > 0 THEN body END AS binary_text,
                       substr(body, ?, ?) AS page, length(body) AS size FROM context_outputs
                WHERE id=? AND session_id=?
            """, (min(offset + 1, 2**63 - 1), limit, result_id, self._session.get())).fetchone()
        if row is None:
            raise ValueError("本会话没有这个结果编号。")
        page, size = row["page"], row["size"]
        # SQLite 的 TEXT 长度与切片遇 NUL 会停止，含 NUL 的文本在 Python 切片。
        if row["binary_text"] is not None:
            body = row["binary_text"]
            page, size = body[offset:offset + limit], len(body)
        start = min(offset, size)
        return f"[字符 {start}..{start + len(page)} / {size}]\n{page}"

    def restore(self, session_id: str) -> ContextRun:
        run = ContextRun(session_id)
        with self.memory.connect() as db:
            db.execute("BEGIN")
            saved = db.execute("SELECT * FROM context_checkpoints WHERE session_id=?", (session_id,)).fetchone()
            if saved:
                run.summary = saved["summary"]
                run.checkpoint = (saved["row_id"], saved["message_offset"])
                rows = db.execute("""
                    SELECT id, messages FROM session_messages WHERE session_id=? AND id>=? ORDER BY id
                """, (session_id, saved["row_id"])).fetchall()
            else:
                rows = db.execute("""
                    SELECT id, messages FROM session_messages WHERE session_id=? ORDER BY id DESC LIMIT 6
                """, (session_id,)).fetchall()[::-1]
        for row in rows:
            skip = run.checkpoint[1] if row["id"] == run.checkpoint[0] else 0
            run.history.extend(messages_from_dict(json.loads(row["messages"])[skip:]))
            run.last_row = row["id"]
            run.rows.append((len(run.history), row["id"], skip))
        return run

    def archive(self, run: ContextRun, messages):
        self.transcripts.mkdir(exist_ok=True)
        with (self.transcripts / f"{uuid4().hex}.jsonl").open("x", encoding="utf-8") as f:
            meta = {"session_id": run.session_id, "previous_summary": run.summary, "covered": run.covered}
            f.write(json.dumps(meta, ensure_ascii=False) + "\n")
            for message in messages:
                f.write(json.dumps(message_to_dict(message), ensure_ascii=False) + "\n")

    def checkpoint(self, run: ContextRun, turn_start: int, new_row: int):
        if not run.covered:
            return
        prev_end = 0
        for end, row_id, skip in run.rows:
            if run.covered <= end:
                cursor = (row_id, skip + run.covered - prev_end)
                break
            prev_end = end
        else:
            cursor = (new_row, run.covered - turn_start)
        with self.memory.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            previous = db.execute("""
                SELECT coalesce(max(id),0) FROM session_messages WHERE session_id=? AND id<?
            """, (run.session_id, new_row)).fetchone()[0]
            if previous != run.last_row:
                return  # 并发任务插入了未见过的记录，不能把游标推进到它之后。
            db.execute("""
                INSERT INTO context_checkpoints VALUES (?, ?, ?, ?)
                ON CONFLICT(session_id) DO UPDATE SET row_id=excluded.row_id,
                    message_offset=excluded.message_offset, summary=excluded.summary
                WHERE (excluded.row_id, excluded.message_offset) >
                      (context_checkpoints.row_id, context_checkpoints.message_offset)
            """, (run.session_id, *cursor, run.summary))
