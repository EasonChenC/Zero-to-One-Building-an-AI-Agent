"""Skill 的元数据模型。正文按需从磁盘加载。"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Skill:
    name: str
    description: str
    path: Path

    def load_instructions(self) -> str:
        text = self.path.read_text(encoding="utf-8-sig")
        if text.startswith("---"):
            end = text.find("\n---", 3)
            if end >= 0:
                text = text[end + len("\n---"):]
        instructions = text.strip()
        if not instructions:
            raise ValueError(f"Skill 正文不能为空：{self.path}")
        return instructions
