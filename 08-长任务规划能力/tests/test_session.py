"""共享会话的离线集成测试，不请求真实模型。"""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from harness.model import ModelError
from harness.state import SessionState
from main import run_cli
from test_harness import FakeModel, call, make_harness


class SessionTests(unittest.TestCase):
    def assert_tool_pairs(self, messages):
        pending = set()
        for message in messages:
            if isinstance(message, ToolMessage):
                self.assertIn(message.tool_call_id, pending)
                pending.remove(message.tool_call_id)
            else:
                self.assertFalse(pending, "工具请求必须在下条用户/助手消息前全部得到结果")
                if isinstance(message, AIMessage):
                    pending.update(item["id"] for item in message.tool_calls)
        self.assertFalse(pending)

    def test_cli_followup_contains_previous_file_and_answer(self):
        with tempfile.TemporaryDirectory() as d:
            Path(d, "a.py").write_text("value = 42", encoding="utf-8")
            model = FakeModel(
                AIMessage(content="", tool_calls=[call("read_file", {"path": "a.py"})]),
                AIMessage(content="文件里定义了 value。"),
                AIMessage(content="刚才的 value 是 42。"),
            )
            inputs = iter(["读取 a.py", "刚才变量的值是什么？", "/exit"])
            outputs = []
            run_cli(make_harness(model, Path(d)), input_fn=lambda _: next(inputs), output_fn=outputs.append)
        history = model.calls[2]
        self.assertEqual([m.content for m in history if isinstance(m, HumanMessage)],
                         ["读取 a.py", "刚才变量的值是什么？"])
        self.assertTrue(any(isinstance(m, ToolMessage) and m.content == "value = 42" for m in history))
        self.assertTrue(any(m.content == "文件里定义了 value。" for m in history))
        self.assertTrue(any("模型请求：1 次 | 工具调用：0 次" in line for line in outputs))
        self.assert_tool_pairs(history)

    def test_default_session_shares_history_but_resets_budgets(self):
        with tempfile.TemporaryDirectory() as d:
            model = FakeModel(
                AIMessage(content="", tool_calls=[call("search_files", {}, "a")]),
                AIMessage(content="完成一"),
                AIMessage(content="", tool_calls=[call("search_files", {}, "b")]),
                AIMessage(content="完成二"),
            )
            harness = make_harness(model, Path(d), max_turns=2, max_tools=1)
            first = harness.run_task("第一次", output_fn=lambda _: None)
            second = harness.run_task("继续", output_fn=lambda _: None)
        for result in (first, second):
            self.assertEqual((result.status, result.turns, result.tool_calls), ("completed", 2, 1))
        self.assertEqual(model.calls[2][0].content, "第一次")

    def test_explicit_sessions_are_isolated_and_empty_goal_does_not_append(self):
        with tempfile.TemporaryDirectory() as d:
            model = FakeModel(AIMessage(content="答一"), AIMessage(content="答二"))
            harness = make_harness(model, Path(d))
            first, second = SessionState(), SessionState()
            harness.run_task("会话一", session=first, output_fn=lambda _: None)
            harness.run_task("会话二", session=second, output_fn=lambda _: None)
            before = list(second.messages)
            result = harness.run_task("  ", session=second, output_fn=lambda _: None)
        self.assertEqual([m.content for m in model.calls[1]], ["会话二"])
        self.assertEqual(second.messages, before)
        self.assertEqual(result.stop_reason, "empty_goal")
        self.assertEqual(harness.session.messages, [])

    def test_cancel_completes_remaining_calls_without_executing_them(self):
        with tempfile.TemporaryDirectory() as d:
            model = FakeModel(
                AIMessage(content="", tool_calls=[
                    call("ask_user", {"question": "继续吗？"}, "ask"),
                    call("write_file", {"path": "skip.txt", "content": "bad"}, "write"),
                ]),
                AIMessage(content="接着聊"),
            )
            harness = make_harness(model, Path(d))
            result = harness.run_task("任务", input_fn=lambda _: "/cancel", output_fn=lambda _: None)
            harness.run_task("新请求", output_fn=lambda _: None)
            self.assertFalse(Path(d, "skip.txt").exists())
        self.assertEqual((result.status, result.tool_calls), ("cancelled", 1))
        history = model.calls[1]
        self.assert_tool_pairs(history)
        replies = [m for m in history if isinstance(m, ToolMessage)]
        self.assertEqual([m.tool_call_id for m in replies], ["ask", "write"])
        self.assertTrue(all(m.status == "error" for m in replies))
        self.assertIn("任务已取消", history[-2].content)

    def test_limits_preserve_valid_history_for_next_request(self):
        for count, budget, turns, expected_executions, expected_status in [
            (4, 20, 8, 0, "max_tool_calls"),  # 超过单轮上限
            (2, 1, 8, 1, "max_tool_calls"),   # 一批调用中耗尽预算
            (1, 20, 1, 1, "max_turns"),      # 工具已完成，模型轮数耗尽
        ]:
            with self.subTest(count=count, budget=budget), tempfile.TemporaryDirectory() as d:
                model = FakeModel(
                    AIMessage(content="", tool_calls=[call("search_files", {}, f"c{i}") for i in range(count)]),
                    AIMessage(content="新任务回复"),
                )
                harness = make_harness(model, Path(d), max_tools=budget, max_turns=turns)
                with patch.object(harness.executor, "execute", wraps=harness.executor.execute) as execute:
                    first = harness.run_task("搜索", output_fn=lambda _: None)
                    self.assertEqual(execute.call_count, expected_executions)
                second = harness.run_task("接下来呢", output_fn=lambda _: None)
                self.assertEqual(first.status, expected_status)
                self.assertEqual(second.status, "completed")
                self.assert_tool_pairs(model.calls[1])

    def test_interrupted_tool_has_unknown_result_and_remaining_calls_are_skipped(self):
        for interruption in (KeyboardInterrupt, EOFError):
            with self.subTest(interruption=interruption), tempfile.TemporaryDirectory() as d:
                model = FakeModel(
                    AIMessage(content="", tool_calls=[
                        call("write_file", {"path": "a.txt", "content": "a"}, "first"),
                        call("search_files", {}, "second"),
                    ]),
                    AIMessage(content="继续"),
                )
                harness = make_harness(model, Path(d), confirm={"write_file"})
                def interrupt(_):
                    raise interruption()
                result = harness.run_task("写文件", input_fn=interrupt, output_fn=lambda _: None)
                harness.run_task("接下来", output_fn=lambda _: None)
                self.assertFalse(Path(d, "a.txt").exists())
                self.assertEqual(result.status, "cancelled")
                self.assert_tool_pairs(model.calls[1])
                replies = [m for m in model.calls[1] if isinstance(m, ToolMessage)]
                self.assertIn("结果未确认", replies[0].content)
                self.assertIn("未执行", replies[1].content)

    def test_model_failure_remains_in_history_and_next_request_can_continue(self):
        with tempfile.TemporaryDirectory() as d:
            model = FakeModel(ModelError("网络请求失败"), AIMessage(content="恢复"))
            harness = make_harness(model, Path(d))
            first = harness.run_task("原任务", output_fn=lambda _: None)
            second = harness.run_task("再试试", output_fn=lambda _: None)
        self.assertEqual(first.status, "error")
        self.assertEqual(second.status, "completed")
        self.assertEqual(model.calls[1][0].content, "原任务")
        self.assertIn("网络请求失败", model.calls[1][1].content)
        self.assert_tool_pairs(model.calls[1])


if __name__ == "__main__":
    unittest.main()
