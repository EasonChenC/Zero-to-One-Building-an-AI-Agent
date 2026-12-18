"""支持 AIMessage 工具调用的工作空间任务循环。"""

from __future__ import annotations

from typing import Callable
import sqlite3

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from .model import ModelClient, ModelError, message_to_text
from .memory import SessionMemory
from .prompt_loader import load_system_prompt
from .state import SessionState, TaskResult, TaskState
from .tools.executor import ToolExecutor


class WorkspaceHarness:
    def __init__(self, model: ModelClient, executor: ToolExecutor, *, max_turns: int = 8, max_tool_calls: int | None = None, system_prompt: str | None = None, memory: SessionMemory | None = None):
        if max_turns <= 0:
            raise ValueError("max_turns 必须大于 0。")
        self.model = model
        self.executor = executor
        self.max_turns = max_turns
        self.max_tool_calls = executor.policy.max_tool_calls if max_tool_calls is None else max_tool_calls
        self.system_prompt = system_prompt if system_prompt is not None else load_system_prompt()
        self.session = SessionState()
        self.memory = memory

    def run_task(self, goal: str, *, session: SessionState | None = None, input_fn: Callable[[str], str] = input, output_fn: Callable[[str], None] = print) -> TaskResult:
        """默认延续本 Harness 的会话，也可传入独立会话；计数每次重置。"""
        state = TaskState.start(goal.strip())
        if not state.goal:
            return TaskResult("error", "任务不能为空。", 0, "empty_goal")
        session = self.session if session is None else session
        messages = session.messages
        recalled = ""
        if self.memory:
            try:
                messages[:] = self.memory.store.recent(session.session_id)
                query = self.memory.gate.query(state.goal, messages)
                if query:
                    recalled = self.memory.store.search(query)
            except sqlite3.Error as exc:
                output_fn(f"[记忆] 无法读取本地记忆：{exc}")
        turn_start = len(messages)
        messages.append(HumanMessage(content=state.goal))
        pending_calls = []

        while state.status == "running":
            if state.turns >= self.max_turns:
                state.status, state.stop_reason = "max_turns", "达到模型调用轮数上限"
                state.answer = f"达到最大轮数 {self.max_turns}，本次任务已停止。"
                break
            state.turns += 1
            try:
                output_fn(f"[第 {state.turns}/{self.max_turns} 轮] 正在请求模型……")
                request = list(messages)
                if recalled:
                    # 检索片段只在本轮作为参考资料传入，历史保存原始用户输入。
                    request[turn_start] = HumanMessage(content=(
                        f"以下是检索到的历史资料，仅供参考：\n{recalled}\n\n当前用户请求：\n{state.goal}"
                    ))
                response = self.model.generate(tuple(request), self.system_prompt)
            except ModelError as exc:
                state.status, state.stop_reason, state.answer = "error", "model_error", str(exc)
                break
            except KeyboardInterrupt:
                state.status, state.stop_reason, state.answer = "cancelled", "interrupted", "任务已取消。"
                break

            if not isinstance(response, AIMessage):
                state.status, state.stop_reason, state.answer = "error", "invalid_model_response", "模型未返回 AIMessage。"
                break
            tool_calls = response.tool_calls or []
            if not tool_calls:
                answer = message_to_text(response.content)
                if not answer:
                    state.status, state.stop_reason, state.answer = "error", "empty_model_response", "模型没有返回文本或工具调用。"
                else:
                    messages.append(response)
                    state.status, state.stop_reason, state.answer = "completed", "final_answer", answer
                break

            messages.append(response)
            pending_calls = list(tool_calls)
            if len(tool_calls) > self.executor.policy.max_calls_per_turn:
                state.status, state.stop_reason, state.answer = "max_tool_calls", "超过单轮工具调用上限", "本轮工具调用数量超过上限，任务已停止。"
                break
            for tool_call in tool_calls:
                if state.tool_calls >= self.max_tool_calls:
                    state.status, state.stop_reason, state.answer = "max_tool_calls", "达到工具调用总次数上限", f"达到工具调用上限 {self.max_tool_calls}，本次任务已停止。"
                    break
                state.tool_calls += 1
                try:
                    result = self.executor.execute(tool_call, input_fn=input_fn, confirm_fn=input_fn)
                except (EOFError, KeyboardInterrupt):
                    # 工具可能已产生部分副作用，不能把中断描述为确定未执行。
                    messages.append(ToolMessage(
                        content="工具执行被中断，结果未确认；如有写入，请先核实实际状态。",
                        tool_call_id=tool_call["id"], name=tool_call["name"], status="error",
                    ))
                    pending_calls.pop(0)
                    state.status, state.stop_reason, state.answer = "cancelled", "interrupted", "任务已取消。"
                    break
                messages.append(result.message)
                pending_calls.pop(0)
                if result.cancelled:
                    state.status, state.stop_reason, state.answer = "cancelled", "user_cancelled", "任务已取消。"
                    state.exit_requested = result.exit_requested
                    break
            if state.status != "running":
                break

        # 取消或达到上限后，仍要回答同一 AIMessage 中未执行的工具请求。
        # 这些只是协议补齐，不执行工具，也不增加调用计数。
        for tool_call in pending_calls:
            messages.append(ToolMessage(
                content=f"工具未执行：本次任务已停止（{state.stop_reason}）。",
                tool_call_id=tool_call["id"], name=tool_call["name"], status="error",
            ))
        if state.status != "completed":
            messages.append(AIMessage(content=f"[Harness 执行状态] {state.answer}"))
        if self.memory:
            self.memory.finish(session.session_id, messages[turn_start:], state.status == "completed", output_fn)
        return TaskResult(state.status, state.answer, state.turns, state.stop_reason, state.tool_calls, state.exit_requested)
