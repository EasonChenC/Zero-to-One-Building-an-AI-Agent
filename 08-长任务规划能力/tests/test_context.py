"""真实 SQLite、文件工具与离线模型共同验证上下文管理。"""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch
from uuid import uuid4

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from harness.config import Settings
from harness.context import ContextManager, ContextRun, ContextStorage
from harness.memory import MemoryManager
from harness.model import ContextLengthError, HarnessModelClient, ModelError
from harness.state import SessionState
from main import build_harness
from test_harness import FakeModel, call


def ignore(_):
    pass


def group(n, size=200):
    name = "read_file"
    return [AIMessage(content="", tool_calls=[call(name, {"path": "a"}, str(n))]),
            ToolMessage(content="a" * size, tool_call_id=str(n), name=name)]


class ContextTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.store = MemoryManager(self.root)
        self.storage = ContextStorage(self.store)
        self.summary = Mock()
        self.summary.generate.return_value = AIMessage(content="用户更正：周六从杭州出发。")
        self.manager = ContextManager(self.storage, self.summary, [], input_budget=30000, batch_chars=16000)

    def build(self, agent, **options):
        settings = Settings("test", "agent", "https://invalid", **options)
        helper = Mock()
        helper.generate.side_effect = lambda _, prompt: AIMessage(
            content='{"retrieve":false}' if "retrieve" in prompt else "已完成旧步骤")
        with patch("main.PROJECT_DIR", self.root), patch("main.HarnessModelClient.claude", return_value=agent), patch(
                "main.HarnessModelClient.deepseek", return_value=helper):
            return build_harness(settings)

    def test_full_file_can_be_read_by_reference_after_restart(self):
        body = "资料\n" * 9000 + "END"
        (self.root / "a").write_text(body, encoding="utf-8")
        agent = FakeModel(AIMessage(content="", tool_calls=[call("read_file", {"path": "a"})]),
                          AIMessage(content="已读"))
        session = SessionState(session_id="one")
        result = self.build(agent).run_task("读取 a", session=session, output_fn=ignore)
        self.assertEqual(result.status, "completed")
        message = agent.calls[1][-1]
        self.assertLess(len(message.content), 2200)
        self.assertEqual(message.tool_call_id, "call-1")
        args = {"result_id": message.response_metadata["result_id"], "offset": len(body)-3, "limit": 3}
        callback = AIMessage(content="", tool_calls=[call("read_tool_result", args)])
        reader = FakeModel(callback, AIMessage(content="END"), callback, AIMessage(content="无权访问"))
        harness = self.build(reader)
        harness.run_task("读最后三个字", session=SessionState(session_id="one"), output_fn=ignore)
        self.assertTrue(reader.calls[1][-1].content.endswith("\nEND"))
        harness.run_task("读相同编号", session=SessionState(session_id="two"), output_fn=ignore)
        self.assertEqual(reader.calls[3][-1].status, "error")

    def test_plain_checksum_question_receives_last_line(self):
        code = uuid4().hex
        path = self.root / "context-demo.txt"
        path.write_text("普通资料。\n" * 5000 + "校验码：" + code, encoding="utf-8")
        def respond(messages, prompt):
            if isinstance(messages[-1], HumanMessage):
                return AIMessage(content="", tool_calls=[call("read_file", {"path": path.name})])
            return AIMessage(content=messages[-1].content.split("校验码：")[-1])
        model = Mock()
        model.generate.side_effect = respond
        harness = self.build(model)
        result = harness.run_task("读取 context-demo.txt，告诉我校验码的值是多少", output_fn=ignore)
        self.assertEqual((result.answer, result.tool_calls), (code, 1))

    def test_large_page_keeps_original_id_and_advances(self):
        body = "普通资料" * 7000
        result_id = self.storage.save_output("one", body)
        self.manager.input_budget = 5000
        offset = 1000
        with self.storage.session("one", self.manager.page_limit(2, "系统")):
            for _ in range(2):
                page = self.storage.read_tool_result(result_id, offset, 4000)
                header, content = page.split("\n", 1)
                self.assertGreater(len(content), 0)
                self.assertLess(len(content), 4000)
                self.assertEqual(content, body[offset:offset + len(content)])
                self.assertIn(f"{offset}..{offset + len(content)}", header)
                run = ContextRun("one", [ToolMessage(content=page, name="read_tool_result", tool_call_id="p")])
                self.manager.store_batch(run, 0, ignore)
                self.assertEqual(run.history[0].content, page)
                offset += len(content)
        with self.store.connect() as db:
            self.assertEqual(db.execute("SELECT count(*) FROM context_outputs").fetchone()[0], 1)

    def test_aggregate_budget_archives_largest_output_only(self):
        run = ContextRun("one")
        run.history = [ToolMessage(content="x" * n, tool_call_id=str(n), name="search")
                       for n in (1800, 1200, 400)]
        self.manager.batch_chars = 3000
        self.manager.store_batch(run, 0, ignore)
        self.assertLessEqual(sum(len(m.content) for m in run.history), 3000)
        self.assertEqual([bool(m.response_metadata) for m in run.history], [True, False, False])
        with self.storage.session("one"):
            self.assertTrue(self.storage.read_tool_result(
                run.history[0].response_metadata["result_id"], limit=1800).endswith("x" * 1800))

    def test_views_preserve_call_groups_goal_user_correction_and_latest_batch(self):
        history = [HumanMessage(content="头部"), AIMessage(content="答"), *group(0)]
        history.extend(AIMessage(content=str(i)) for i in range(20))
        start = len(history)
        history += [HumanMessage(content="任务"), AIMessage(content="", tool_calls=[call("ask_user", {})]),
                    ToolMessage(content="南京不去了", tool_call_id="call-1", name="ask_user")]
        for i in range(45):
            history.extend(group(i + 1))
        ids = [str(i) for i in range(100, 104)]
        history.append(AIMessage(content="", tool_calls=[call("search", {}, i) for i in ids]))
        history.extend(ToolMessage(content="z" * 140, tool_call_id=i, name="search") for i in ids)
        run = ContextRun("one", history)
        view = self.manager.prepare(run, start, "", "", ignore)
        texts = [m.content for m in view]
        self.assertIn("任务", texts)
        self.assertIn("南京不去了", texts)
        self.assertTrue(any("已省略" in text for text in texts))
        self.assertEqual(view[3].tool_call_id, "0")
        self.assertIn("省略", view[3].content)
        self.assertEqual(history[3].content, "a" * 200)
        self.assertEqual(texts[-4:], ["z" * 140] * 4)
        pending = []
        for m in view:
            if isinstance(m, ToolMessage):
                self.assertEqual(m.tool_call_id, pending.pop(0))
            else:
                self.assertFalse(pending)
                if isinstance(m, AIMessage):
                    pending = [c["id"] for c in m.tool_calls]
        self.assertFalse(pending)

    def test_summary_reads_canonical_history_and_recovers_exact_offset(self):
        first = [HumanMessage(content="先查询"), *group(0, 2000), AIMessage(content="查完了")]
        self.store.append_turn("one", first, completed=True)
        run = self.storage.restore("one")
        start = len(run.history)
        run.history.extend([HumanMessage(content="继续"), *group(1), *group(2), *group(3), *group(4)])
        self.manager.input_budget = 2800
        self.manager.prepare(run, start, "", "", ignore, rejected_size=4000)
        self.assertGreater(run.covered, start)
        calls = "".join(c.args[0][0].content for c in self.summary.generate.call_args_list)
        self.assertIn("a" * 160, calls)
        snapshot, = self.storage.transcripts.glob("*.jsonl")
        saved = [json.loads(s) for s in snapshot.read_text(encoding="utf-8").splitlines()]
        self.assertEqual(saved[3]["data"]["content"], "a" * 2000)
        cursor = run.covered
        row = self.store.append_turn("one", run.history[start:], completed=True)
        self.storage.checkpoint(run, start, row)
        restored = ContextStorage(self.store).restore("one")
        self.assertEqual(restored.summary, run.summary)
        self.assertEqual(restored.history, run.history[cursor:])
        restored.history.append(HumanMessage(content="接着说"))
        self.summary.reset_mock()
        view = self.manager.prepare(restored, len(restored.history)-1, "", "", ignore)
        self.assertIn(restored.summary, view[0].content)
        self.summary.generate.assert_not_called()

    def test_summary_failure_keeps_previous_progress_and_stops_after_three(self):
        run = ContextRun("one", [HumanMessage(content="x" * 1500), HumanMessage(content="继续")], summary="旧摘要")
        self.manager.input_budget = 1000
        self.summary.generate.side_effect = ModelError("offline")
        for _ in range(4):
            view = self.manager.prepare(run, 1, "", "", ignore)
            self.assertLessEqual(self.manager.estimate("", view), 1000)
            self.assertEqual((run.summary, run.covered), ("旧摘要", 0))
        self.assertEqual(self.summary.generate.call_count, 3)

    def test_server_overflow_retries_only_the_model_with_smaller_request(self):
        agent = FakeModel(AIMessage(content="", tool_calls=[call("read_file", {"path": "a"})]),
                          ContextLengthError("over"), AIMessage(content="完成"))
        (self.root / "a").write_text("a" * 22000, encoding="utf-8")
        harness = self.build(agent)
        with patch.object(harness.executor, "execute", wraps=harness.executor.execute) as execute:
            result = harness.run_task("读取文件", output_fn=ignore)
        self.assertEqual((result.status, result.turns, result.tool_calls), ("completed", 3, 1))
        execute.assert_called_once()
        sizes = [harness.context.estimate(harness.system_prompt, m) for m in agent.calls]
        self.assertLess(sizes[2], sizes[1])
        self.assertEqual(agent.calls[1][-1].tool_call_id, agent.calls[2][-1].tool_call_id)

    def test_base_prompt_schemas_and_current_goal_can_exhaust_budget(self):
        agent = FakeModel()
        harness = self.build(agent, context_window=4000, max_tokens=2000, context_margin=1950)
        result = harness.run_task("完整用户输入", output_fn=ignore)
        self.assertEqual((result.status, result.turns), ("error", 0))
        self.assertIn("上下文预算", result.answer)
        self.assertFalse(agent.calls)
        self.assertGreater(harness.context.schema_bytes, 50)

    def test_only_context_specific_provider_errors_are_retryable(self):
        for detail, expected in [("prompt is too long: 123 tokens", ContextLengthError),
                                 ("invalid tool schema", ModelError)]:
            exc = RuntimeError()
            exc.body = {"error": {"type": "invalid_request_error", "message": detail}}
            client = HarnessModelClient(Mock(), "Claude")
            client._model.invoke.side_effect = exc
            with self.assertRaises(ModelError) as error:
                client.generate([], "")
            self.assertIs(type(error.exception), expected)

