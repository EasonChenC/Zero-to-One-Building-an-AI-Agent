"""一次运行所绑定的计划；只把本轮所需的进度放入模型请求。"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Annotated, Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, StringConstraints


class Todo(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    content: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
    status: Literal["pending", "in_progress", "completed"]


@dataclass
class PlanRun:
    session_id: str
    goal: str
    plan_id: str = field(default_factory=lambda: uuid4().hex)
    todos: list[Todo] = field(default_factory=list)
    revision: int = 0
    rounds_since_update: int = 0
    final_check: bool = False
    unverified_files: set[Path] = field(default_factory=set)

    def observe_file(self, name: str, args: dict, root: Path) -> bool:
        if name in {"write_file", "read_file"}:
            path = (root / args["path"]).resolve()
            if name == "write_file":
                self.unverified_files.add(path)
                return True
            if path in self.unverified_files:
                self.unverified_files.remove(path)
                return True
        return False

    @property
    def unfinished(self):
        return [todo for todo in self.todos if todo.status != "completed"]

    def render(self):
        marks = {"pending": "[ ]", "in_progress": "[▸]", "completed": "[✓]"}
        return "\n".join(f"{marks[t.status]} {t.content}" for t in self.todos)

    def request_note(self):
        if not self.todos:
            return ""
        note = f"[当前任务计划]\n原目标：{self.goal}\n{self.render()}"
        if self.unverified_files:
            note += "\n本计划写入后等待读回：" + "、".join(sorted(map(str, self.unverified_files)))
        if self.final_check:
            note += "\n最终答复前请核实剩余项，根据真实结果更新清单；遇到阻碍请说明。"
        elif self.rounds_since_update >= 3 and self.unfinished:
            note += "\n[进度提醒] 已连续三轮没有更新计划，请对照实际结果检查待办。"
        return note
