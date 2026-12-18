"""Skill 注册表。"""

from __future__ import annotations

from ..registry import NamedRegistry
from .models import Skill


class SkillRegistry(NamedRegistry[Skill]):
    """管理 Skill 元数据，并提供按需加载入口。"""

    def load(self, name: str) -> str:
        skill = self.get(name)
        if skill is None:
            raise KeyError(f"未找到 Skill：{name}")
        return skill.load_instructions()
