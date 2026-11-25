"""Skill 相关工具定义。

Skill 的持久化和读取通过工具协议暴露，因此工具定义统一放在
``harness/tools`` 下。``harness/skills`` 只负责领域对象和发现逻辑。
"""

from __future__ import annotations

from pathlib import Path

from langchain_core.tools import StructuredTool

from ..skills.models import Skill
from ..skills.registry import SkillRegistry


def build_skill_tools(registry: SkillRegistry, skills_root: Path) -> list[StructuredTool]:
    """构造 Skill 工具。写入工具由 ToolPolicy 要求用户确认。"""

    root = skills_root.resolve()

    def load_skill(name: str) -> str:
        """加载指定 Skill 的完整工作流程。"""
        return f"已加载 Skill：{name}\n\n{registry.load(name)}"

    def create_skill(name: str, description: str, instructions: str) -> str:
        """创建一个 Skill 文件。调用方应先经过验证和写入确认。"""
        _validate_name(name)
        if registry.get(name) is not None:
            raise FileExistsError(f"Skill 已注册：{name}")
        target = root / name / "SKILL.md"
        if target.exists():
            raise FileExistsError(f"Skill 已存在：{name}")
        target.parent.mkdir(parents=True, exist_ok=False)
        target.write_text(_render(name, description, instructions), encoding="utf-8")
        registry.register(Skill(name=name, description=description.strip(), path=target))
        return f"已创建 Skill：{name}"

    def update_skill(name: str, description: str, instructions: str) -> str:
        """更新一个已有 Skill 文件。调用方应先经过版本和写入确认。"""
        _validate_name(name)
        target = root / name / "SKILL.md"
        if not target.is_file():
            raise FileNotFoundError(f"Skill 不存在：{name}")
        target.write_text(_render(name, description, instructions), encoding="utf-8")
        registry.replace(Skill(name=name, description=description.strip(), path=target))
        return f"已更新 Skill：{name}"

    return [
        StructuredTool.from_function(load_skill, name="load_skill", description="按名称加载 Skill 的完整工作流程。"),
        StructuredTool.from_function(create_skill, name="create_skill", description="创建一个新的 SKILL.md。仅保存经过验证且具有复用价值的方法。"),
        StructuredTool.from_function(update_skill, name="update_skill", description="更新已有 SKILL.md。仅合并经过验证的新步骤。"),
    ]


def _validate_name(name: str) -> None:
    invalid = '<>:"/\\|?*'
    if not name or name in {".", ".."} or any(char in name for char in invalid):
        raise ValueError("Skill name 必须是单层目录名")


def _render(name: str, description: str, instructions: str) -> str:
    if not description.strip() or not instructions.strip():
        raise ValueError("description 和 instructions 不能为空")
    return f"---\nname: {name}\ndescription: {description.strip()}\n---\n\n{instructions.strip()}\n"
