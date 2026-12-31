"""支持 AIMessage 工具调用的工作空间任务循环。"""

from __future__ import annotations

from typing import Callable
import sqlite3
from contextlib import ExitStack

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from .context import ContextManager, ContextRun
from .model import ContextLengthError, ModelClient, ModelError, message_to_text
from .memory import SessionMemory
from .planning import PlanConflict, PlanRun, PlanStore
from .prompt_loader import load_system_prompt
from .state import SessionState, TaskResult, TaskState
from .tools.executor import ToolExecutor


class WorkspaceHarness:
    def __init__(self, model: ModelClient, executor: ToolExecutor, *, max_turns: int = 8, max_tool_calls: int | None = None, system_prompt: str | None = None, memory: SessionMemory | None = None, context: ContextManager | None = None, plans: PlanStore | None = None):
        if max_turns <= 0:
            raise ValueError("max_turns 必须大于 0。")
        self.model = model
        self.executor = executor
        self.max_turns = max_turns
        self.max_tool_calls = executor.policy.max_tool_calls if max_tool_calls is None else max_tool_calls
        self.system_prompt = system_prompt if system_prompt is not None else load_system_prompt()
        self.session = SessionState()
        self.memory = memory
        self.context = context
        self.plans = plans

    def run_task(self, goal: str, *, session: SessionState | None = None, input_fn: Callable[[str], str] = input, output_fn: Callable[[str], None] = print) -> TaskResult:
        """默认延续本 Harness 的会话，也可传入独立会话；计数每次重置。"""
        state = TaskState.start(goal.strip())
        if not state.goal:
            return TaskResult("error", "任务不能为空。", 0, "empty_goal")
        session = self.session if session is None else session
        try:
            plan = (self.plans.start(session.session_id, state.goal, input_fn, output_fn) if self.plans
                    else PlanRun(session.session_id, state.goal))
        except (EOFError, KeyboardInterrupt, InterruptedError) as exc:
            return TaskResult("cancelled", "已取消选择计划。", 0, "interrupted",
                              exit_requested=str(exc) in ("/exit", "/quit"))
        except (sqlite3.Error, PlanConflict) as exc:
            return TaskResult("error", f"无法恢复计划：{exc}", 0, "plan_error")
        messages = session.messages
        recalled = ""
        run = ContextRun(session.session_id)
        if self.context:
            try:
                run = self.context.storage.restore(session.session_id)
                messages[:] = run.history
            except sqlite3.Error as exc:
                output_fn(f"[上下文] 无法恢复进度，使用当前会话：{exc}")
            run.history = messages
        if self.memory:
            try:
                if not self.context:
                    messages[:] = self.memory.store.recent(session.session_id)
                query = self.memory.gate.query(state.goal, messages)
                if query:
                    recalled = self.memory.store.search(query)
            except sqlite3.Error as exc:
                output_fn(f"[记忆] 无法读取本地记忆：{exc}")
        turn_start = len(messages)
        messages.append(HumanMessage(content=state.goal))
        pending_calls = []
        batch_start = None
        rejected_size = None

        while state.status == "running":
            if state.turns >= self.max_turns:
                state.status, state.stop_reason = "max_turns", "达到模型调用轮数上限"
                state.answer = f"达到最大轮数 {self.max_turns}，本次任务已停止。"
                break
            try:
                run.plan_note = plan.request_note()
                if self.context:
                    request = self.context.prepare(run, turn_start, self.system_prompt, recalled, output_fn,
                                                   rejected_size=rejected_size)
                else:
                    request = list(messages)
                if recalled and not self.context:
                    # 检索片段只在本轮作为参考资料传入，历史保存原始用户输入。
                    request[turn_start] = HumanMessage(content=(
                        f"以下是检索到的历史资料，仅供参考：\n{recalled}\n\n当前用户请求：\n{state.goal}"
                    ))
                if run.plan_note and not self.context:
                    request[turn_start] = HumanMessage(content=f"{request[turn_start].content}\n\n{run.plan_note}")
                state.turns += 1
                output_fn(f"[第 {state.turns}/{self.max_turns} 轮] 正在请求模型……")
                response = self.model.generate(tuple(request), self.system_prompt)
                if plan.rounds_since_update >= 3:
                    plan.rounds_since_update = 0
                rejected_size = None
            except ContextLengthError as exc:
                if self.context and rejected_size is None and state.turns < self.max_turns:
                    rejected_size = self.context.estimate(self.system_prompt, request)
                    output_fn("[上下文] 服务端报告输入过长，将缩小请求后重试一次。")
                    continue
                state.status, state.stop_reason, state.answer = "error", "context_length", str(exc)
                break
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
                elif plan.unfinished or (plan.todos and plan.unverified_files):
                    if not plan.final_check and state.turns < self.max_turns:
                        plan.final_check = True
                        continue
                    state.status, state.stop_reason = "paused", "unfinished_plan"
                    state.answer = "本次执行已暂停，计划中仍有未完成项。"
                else:
                    messages.append(response)
                    state.status, state.stop_reason, state.answer = "completed", "final_answer", answer
                break

            messages.append(response)
            todo_updated = False
            batch_start = len(messages)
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
                    with ExitStack() as scope:
                        if self.context:
                            page_limit = self.context.page_limit(len(tool_calls), self.system_prompt)
                            scope.enter_context(self.context.storage.session(session.session_id, page_limit))
                        if self.plans:
                            scope.enter_context(self.plans.bind(plan))
                        result = self.executor.execute(tool_call, input_fn=input_fn, confirm_fn=input_fn)
                except PlanConflict as exc:
                    messages.append(ToolMessage(content=str(exc), name=tool_call["name"],
                                                tool_call_id=tool_call["id"], status="error"))
                    pending_calls.pop(0)
                    state.status, state.stop_reason, state.answer = "error", "plan_conflict", str(exc)
                    break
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
                if self.plans and plan.todos and result.message.status == "success" and plan.observe_file(
                    tool_call["name"], tool_call["args"], self.plans.workspace
                ):
                    try:
                        self.plans.save(plan, plan.todos, "active")
                    except (PlanConflict, sqlite3.Error) as exc:
                        state.status, state.stop_reason = "error", "plan_error"
                        state.answer = f"文件操作已执行，保存核验进度失败：{exc}"
                        break
                if tool_call["name"] == "todo_write" and result.message.status == "success":
                    todo_updated = True
                    output_fn(f"[计划] {plan.goal}\n{plan.render()}")
                if plan.todos and result.denied:
                    state.status, state.stop_reason, state.answer = "paused", "tool_denied", result.message.content
                    break
                if result.cancelled:
                    state.status, state.stop_reason, state.answer = "cancelled", "user_cancelled", "任务已取消。"
                    state.exit_requested = result.exit_requested
                    break
            if state.status != "running":
                break
            if plan.todos:
                if todo_updated:
                    plan.rounds_since_update = 0
                    plan.final_check = False
                else:
                    plan.rounds_since_update += 1
            if self.context:
                self.context.store_batch(run, batch_start, output_fn)
            batch_start = None

        # 取消或达到上限后，仍要回答同一 AIMessage 中未执行的工具请求。
        # 这些只是协议补齐，不执行工具，也不增加调用计数。
        for tool_call in pending_calls:
            messages.append(ToolMessage(
                content=f"工具未执行：本次任务已停止（{state.stop_reason}）。",
                tool_call_id=tool_call["id"], name=tool_call["name"], status="error",
            ))
        if self.context and batch_start is not None:
            self.context.store_batch(run, batch_start, output_fn)
        if self.plans and plan.revision and state.stop_reason not in {"plan_conflict", "plan_error"}:
            outcome = "completed" if state.status == "completed" else "paused"
            try:
                self.plans.save(plan, plan.todos, outcome)
            except (sqlite3.Error, PlanConflict) as exc:
                state.status, state.stop_reason, state.answer = "error", "plan_error", f"无法保存计划结束状态：{exc}"
            else:
                if outcome == "paused":
                    state.answer += f"\n[已保存计划] {plan.goal}\n{plan.render()}"
        if state.status != "completed":
            messages.append(AIMessage(content=f"[Harness 执行状态] {state.answer}"))
        if self.memory:
            row_id = self.memory.finish(session.session_id, messages[turn_start:], state.status == "completed", output_fn)
            if self.context and row_id is not None:
                try:
                    self.context.storage.checkpoint(run, turn_start, row_id)
                except sqlite3.Error as exc:
                    output_fn(f"[上下文] 摘要进度未能保存：{exc}")
        return TaskResult(state.status, state.answer, state.turns, state.stop_reason, state.tool_calls, state.exit_requested)
