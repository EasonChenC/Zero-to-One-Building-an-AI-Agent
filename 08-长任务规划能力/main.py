"""终端入口：创建文件工具、注册表和支持工具调用的 Harness。"""

from __future__ import annotations

import sys
import argparse
from pathlib import Path
from typing import Callable

from langchain_core.tools import StructuredTool
from langchain_anthropic.chat_models import convert_to_anthropic_tool

from harness.config import ConfigurationError, Settings
from harness.context import ContextManager, ContextStorage
from harness.planning import PlanStore
from harness.mcp import connect_mcp_tools
from harness.loop import WorkspaceHarness
from harness.model import HarnessModelClient
from harness.memory import RetrievalGate, SessionMemory
from harness.memory import MemoryManager
from harness.prompt_loader import load_system_prompt
from harness.state import SessionState
from harness.skills import SkillLoader, SkillRegistry
from harness.tools import ToolExecutor, ToolPolicy, ToolRegistry, build_file_tools, build_skill_tools


PROJECT_DIR = Path(__file__).resolve().parent


def build_harness(settings: Settings, mcp_tools=()) -> WorkspaceHarness:
    file_tools = build_file_tools(PROJECT_DIR)
    skills_root = PROJECT_DIR / "skills"
    skill_registry = SkillRegistry(SkillLoader().discover(skills_root))

    def ask_user(question: str) -> str:
        """当缺少完成任务所需的信息时向用户提问。由 Harness 接管。"""
        return question

    ask_user = StructuredTool.from_function(
        ask_user,
        name="ask_user",
        description="当缺少完成任务所需的信息时向用户提问。由 Harness 接管并等待用户回答。",
    )
    store = MemoryManager(PROJECT_DIR)
    storage = ContextStorage(store)
    plans = PlanStore(store)
    todo_write = StructuredTool.from_function(plans.todo_write, handle_tool_error=True,
                                              handle_validation_error="请提交完整清单，包含非空 content 和有效的 status。")
    save_note = StructuredTool.from_function(store.save_note)
    read_result = StructuredTool.from_function(storage.read_tool_result)
    registry = ToolRegistry([ask_user, save_note, read_result, todo_write, *file_tools, *build_skill_tools(skill_registry), *mcp_tools])
    policy = ToolPolicy(
        max_tool_calls=settings.max_tool_calls,
        max_calls_per_turn=settings.max_calls_per_turn,
        allowed_tools=registry.names(),
        require_confirmation=frozenset({"write_file"}),
    )
    executor = ToolExecutor(registry, policy)
    system_prompt = load_system_prompt(skill_summaries=skill_registry.summaries())
    memory_model = HarnessModelClient.deepseek(settings)
    return WorkspaceHarness(
        HarnessModelClient.claude(settings, tools=registry.all()),
        executor,
        max_turns=settings.max_turns,
        system_prompt=system_prompt,
        plans=plans,
        context=ContextManager(storage, memory_model, [convert_to_anthropic_tool(t) for t in registry.all()],
                               input_budget=settings.context_window - settings.max_tokens - settings.context_margin,
                               batch_chars=settings.tool_batch_chars),
        memory=SessionMemory(store, memory_model,
                             settings.memory_interval, gate=RetrievalGate(settings.typesafe_api_key, primary=memory_model)),
    )


def run_cli(harness: WorkspaceHarness, *, session_id: str = "default", input_fn: Callable[[str], str] = input, output_fn: Callable[[str], None] = print) -> int:
    session = SessionState(session_id=session_id)
    output_fn("工作空间任务助手已启动。当前可读取、搜索和写入本章工作区内的文本文件。")
    output_fn("/exit 退出程序；任务内 /cancel 取消当前任务。")
    if harness.memory:
        output_fn(f"当前会话：{session_id}。重启后可恢复最近对话，长期记忆可在 MEMORY.md 查看。")
    while True:
        try:
            goal = input_fn("\n你：").strip()
        except (EOFError, KeyboardInterrupt):
            output_fn("\n已退出。")
            return 0
        if goal.lower() in ("/exit", "/quit"):
            output_fn("已退出。")
            return 0
        if not goal:
            continue
        if goal.lower() == "/cancel":
            output_fn("当前没有正在执行的任务，请输入任务或 /exit。")
            continue
        result = harness.run_task(goal, session=session, input_fn=input_fn, output_fn=output_fn)
        output_fn(f"\n助手：{result.answer}")
        output_fn(f"[状态：{result.status} | 模型请求：{result.turns} 次 | 工具调用：{result.tool_calls} 次]")
        if result.exit_requested:
            output_fn("已退出。")
            return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="带本地记忆的工作空间助手")
    parser.add_argument("--session", default="default", help="会话名称，相同名称恢复最近对话")
    args = parser.parse_args()
    try:
        settings = Settings.from_env()
    except (ConfigurationError, OSError, UnicodeError) as exc:
        print(f"配置加载失败：{exc}")
        print("请填写本章目录下的 .env；配置字段可参见 .env.example。")
        return 1
    with connect_mcp_tools(settings) as tools:
        return run_cli(build_harness(settings, tools), session_id=args.session)


if __name__ == "__main__":
    sys.exit(main())
