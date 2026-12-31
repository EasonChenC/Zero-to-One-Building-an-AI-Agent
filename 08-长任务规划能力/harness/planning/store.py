"""按会话保存完整计划快照；每次替换和状态变化均检查版本。"""

import json
import re
from pathlib import Path
from contextlib import contextmanager
from contextvars import ContextVar

from langchain_core.tools import ToolException

from ..memory.store import MemoryManager
from .plan import PlanRun, Todo


class PlanConflict(RuntimeError):
    pass


class PlanStore:
    def __init__(self, memory: MemoryManager):
        self.memory = memory
        self.workspace = memory.path.parent.parent
        self._bound = ContextVar("planning_run")
        with memory.connect() as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS plans (
                    plan_id TEXT PRIMARY KEY, session_id TEXT NOT NULL, goal TEXT NOT NULL,
                    todos_json TEXT NOT NULL, unverified_files TEXT NOT NULL DEFAULT '[]', status TEXT NOT NULL
                    CHECK(status IN ('active','paused','completed')),
                    revision INTEGER NOT NULL, updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                );
                CREATE INDEX IF NOT EXISTS plans_by_session ON plans(session_id, status, updated_at);
            """)

    def start(self, session_id, goal, input_fn, output_fn):
        run = PlanRun(session_id, goal)
        resume = re.match(r"^(?:(?:请|帮我)\s*)*(?:继续|接着|恢复|resume\b)(.*)$", goal, re.I)
        if not resume:
            return run
        with self.memory.connect() as db:
            rows = db.execute("""
                SELECT * FROM plans WHERE session_id=? AND status IN ('active','paused')
                ORDER BY updated_at DESC, rowid DESC
            """, (session_id,)).fetchall()
        if not rows:
            return run
        hint = re.sub(r"^(?:执行|完成|处理|一下|刚才的?|上次的?|之前的?|那个|这个|的|\s)+",
                      "", resume[1]).strip(" 。！？")
        matches = [r for r in rows if hint and (hint in r["goal"] or r["goal"] in hint)]
        refers_back = re.search(r"刚才|上次|之前|那个|这个|原来|未完成|计划|任务", resume[1])
        if hint and not matches and not refers_back:
            return run  # “继续查天气”等新目标不能接管旧计划。
        choices = matches or rows
        if len(choices) > 1:
            for i, row in enumerate(choices, 1):
                output_fn(f"[计划 {i}] {row['goal']}")
            while True:
                answer = input_fn("继续哪份计划？输入序号，或 /cancel 取消：").strip()
                if answer in {"/cancel", "/quit", "/exit"}:
                    raise InterruptedError(answer)
                if answer in {str(i) for i in range(1, len(choices) + 1)}:
                    choices = [choices[int(answer) - 1]]
                    break
        row = choices[0]
        run = PlanRun(session_id, row["goal"], row["plan_id"],
                      [Todo.model_validate(t) for t in json.loads(row["todos_json"])], row["revision"])
        run.unverified_files = {Path(p) for p in json.loads(row["unverified_files"])}
        self.save(run, run.todos, "active")
        output_fn("[计划] 已恢复 " + run.goal + "\n" + run.render())
        return run

    @contextmanager
    def bind(self, run):
        token = self._bound.set(run)
        try:
            yield
        finally:
            self._bound.reset(token)

    def todo_write(self, todos: list[Todo]) -> str:
        """提交当前任务的完整有序清单。每项包含 content 和 status，最多一项 in_progress。"""
        if not todos or sum(t.status == "in_progress" for t in todos) > 1:
            raise ToolException("清单至少需要一项，且最多只能有一项正在进行。请重新提交完整清单。")
        run = self._bound.get()
        if all(t.status == "completed" for t in todos) and run.unverified_files:
            paths = "、".join(sorted(map(str, run.unverified_files)))
            raise ToolException(f"请先读回并核对本次写入的文件，再完成计划：{paths}")
        self.save(run, todos, "active")
        return run.render()

    def save(self, run: PlanRun, todos: list[Todo], status: str):
        payload = json.dumps([t.model_dump() for t in todos], ensure_ascii=False)
        files = json.dumps(sorted(map(str, run.unverified_files)), ensure_ascii=False)
        with self.memory.connect() as db:
            if run.revision == 0:
                db.execute("""
                    INSERT INTO plans(plan_id, session_id, goal, todos_json, unverified_files, status, revision)
                    VALUES (?,?,?,?,?,?,1)
                """, (run.plan_id, run.session_id, run.goal, payload, files, status))
            else:
                changed = db.execute("""
                    UPDATE plans SET todos_json=?, unverified_files=?, status=?, revision=revision+1,
                        updated_at=CURRENT_TIMESTAMP
                    WHERE plan_id=? AND session_id=? AND revision=?
                """, (payload, files, status, run.plan_id, run.session_id, run.revision))
                if changed.rowcount != 1:
                    raise PlanConflict("计划已由其他运行更新，请继续最新计划。")
        run.todos = list(todos)
        run.revision += 1
