"""加载版本化的提示词资源；提示词正文不写在 Python 源码中。"""

from __future__ import annotations

from pathlib import Path

from langchain_core.prompts import PromptTemplate


PROMPT_PATH = Path(__file__).resolve().parent.parent / "prompts" / "workspace-assistant.md"
MAX_PROMPT_BYTES = 128 * 1024


class PromptLoadError(RuntimeError):
    """提示词资源不存在、过大或无法读取。"""


def load_system_prompt(path: Path = PROMPT_PATH, *, skill_summaries: list[dict[str, str]] | None = None) -> str:
    """用 LangChain 模板加载系统提示词并渲染 Skill 摘要。"""
    try:
        if not path.is_file():
            raise PromptLoadError(f"提示词文件不存在：{path}")
        if path.stat().st_size > MAX_PROMPT_BYTES:
            raise PromptLoadError("提示词文件过大，拒绝加载。")
        # Read the repository prompt explicitly as UTF-8 before handing it to
        # LangChain. ``PromptTemplate.from_file`` uses the platform default
        # encoding in the installed LangChain version, which is GBK on many
        # Windows systems and cannot decode this UTF-8 Chinese prompt.
        template_text = path.read_text(encoding="utf-8-sig")
        template = PromptTemplate.from_template(
            template_text,
            template_format="f-string",
        )
        prompt = template.format(skill_catalog=_format_skill_catalog(skill_summaries or [])).strip()
    except ValueError as exc:
        raise PromptLoadError(f"提示词模板格式不正确：{path}") from exc
    except (OSError, UnicodeError) as exc:
        raise PromptLoadError(f"无法读取提示词文件：{path}") from exc
    if not prompt:
        raise PromptLoadError(f"提示词文件为空：{path}")
    return prompt


def _format_skill_catalog(summaries: list[dict[str, str]]) -> str:
    """把 Skill 元数据渲染成紧凑目录，不加载 Skill 正文。"""
    lines = []
    for summary in summaries:
        name = str(summary.get("name", "")).strip()
        description = str(summary.get("description", "")).strip()
        if name and description:
            lines.append(f"- {name}：{description}")
    return "\n".join(lines) if lines else "暂无可用 Skill。"
