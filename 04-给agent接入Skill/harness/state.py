"""会话保存消息历史；任务状态只记录本次请求的执行进度。"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

from langchain_core.messages import BaseMessage


TaskStatus = Literal["running", "completed", "cancelled", "max_turns", "max_tool_calls", "error"]


@dataclass
class SessionState:
    """一次对话的内存上下文，程序退出后不持久保存。"""

    messages: list[BaseMessage] = field(default_factory=list)


@dataclass
class TaskState:
    goal: str
    turns: int = 0
    tool_calls: int = 0
    status: TaskStatus = "running"
    answer: str = ""
    stop_reason: str = ""
    exit_requested: bool = False

    @classmethod
    def start(cls, goal: str) -> "TaskState":
        return cls(goal=goal)


@dataclass(frozen=True)
class TaskResult:
    status: TaskStatus
    answer: str
    turns: int
    stop_reason: str
    tool_calls: int = 0
    exit_requested: bool = False
