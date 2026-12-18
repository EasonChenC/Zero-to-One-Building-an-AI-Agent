"""扫描 skills/*/SKILL.md，并只解析元数据。"""

from __future__ import annotations

from pathlib import Path

from .models import Skill


class SkillLoader:
    def discover(self, root: Path) -> list[Skill]:
        root = root.resolve()
        if not root.is_dir():
            return []
        skills: list[Skill] = []
        for path in sorted(root.glob("*/SKILL.md")):
            try:
                name, description = self._metadata(path)
            except (OSError, UnicodeError, ValueError):
                continue
            skills.append(Skill(name=name, description=description, path=path))
        return skills

    def _metadata(self, path: Path) -> tuple[str, str]:
        text = path.read_text(encoding="utf-8-sig")
        if not text.startswith("---"):
            raise ValueError("SKILL.md 缺少 front matter")
        end = text.find("\n---", 3)
        if end < 0:
            raise ValueError("SKILL.md 的 front matter 未闭合")
        values: dict[str, str] = {}
        for line in text[3:end].splitlines():
            if not line.strip() or line.lstrip().startswith("#"):
                continue
            if ":" not in line:
                raise ValueError("front matter 必须使用 key: value")
            key, value = line.split(":", 1)
            values[key.strip()] = value.strip().strip("'\"")
        name = values.get("name", "").strip()
        description = values.get("description", "").strip()
        if not name or not description:
            raise ValueError("Skill 必须有 name 和 description")
        if name != path.parent.name:
            raise ValueError("Skill name 必须与目录名一致")
        return name, description
