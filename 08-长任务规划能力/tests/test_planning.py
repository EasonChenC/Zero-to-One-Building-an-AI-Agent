"""使用真实注册表、上下文和 SQLite 验证规划的跨轮次行为。"""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from langchain_core.messages import AIMessage, ToolMessage

from harness.config import Settings
from harness.model import ContextLengthError
from harness.planning import PlanConflict, PlanRun
from harness.planning.plan import Todo
from harness.state import SessionState
from main import build_harness
from test_harness import FakeModel, call


def steps(*statuses):
    names = ["核对测试记录", "写入并检查报告"]
    return [{"content": name, "status": status} for name, status in zip(names, statuses)]


def invoke(name, args, call_id):
    return AIMessage(content="", tool_calls=[call(name, args, call_id)])


def update(items, call_id="plan"):
    return invoke("todo_write", {"todos": items}, call_id)


def read(path, call_id):
    return invoke("read_file", {"path": path}, call_id)


class PlanningTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        (self.root / "tests.txt").write_text("F03 缺少记录", encoding="utf-8")
        self.logs = []

    def build(self, *responses, max_turns=12):
        model = FakeModel(*responses)
        helper = FakeModel(*[AIMessage(content='{"retrieve": false}') for _ in range(6)])
        settings = Settings("test", "agent", "https://invalid", max_turns=max_turns)
        with patch("main.PROJECT_DIR", self.root), patch("main.HarnessModelClient.claude", return_value=model), patch(
                "main.HarnessModelClient.deepseek", return_value=helper):
            return build_harness(settings)

    def run_agent(self, harness, goal, *, session="a", answer=None):
        def ask(question):
            if answer is None:
                self.fail(f"意外提问：{question}")
            return answer
        return harness.run_task(goal, session=SessionState(session_id=session),
                                output_fn=self.logs.append, input_fn=ask)

    def rows(self, harness):
        with harness.plans.memory.connect() as db:
            return db.execute("SELECT * FROM plans ORDER BY rowid").fetchall()

    def test_cancel_restart_and_verify_delivery(self):
        initial = steps("completed", "in_progress")
        write = invoke("write_file", {"path": "report.md", "content": "F03 缺少记录"}, "write")
        first = self.build(read("tests.txt", "source"), update(initial), write)
        result = self.run_agent(first, "核对测试记录并写入报告", answer="/cancel")
        self.assertEqual(result.status, "cancelled")
        self.assertFalse((self.root / "report.md").exists())
        row, = self.rows(first)
        self.assertEqual(row["status"], "paused")
        self.assertEqual(json.loads(row["todos_json"]), initial)
        second = self.build(write, read("report.md", "verify"), update(steps("completed", "completed")),
                            AIMessage(content="已交付报告"))
        result = self.run_agent(second, "继续刚才的发布核对", answer="yes")
        self.assertEqual(result.status, "completed")
        self.assertIn("[当前任务计划]", second.model.calls[0][-1].content)
        self.assertIn("核对测试记录并写入报告", second.model.calls[0][-1].content)
        self.assertEqual((self.root / "report.md").read_text(encoding="utf-8"), "F03 缺少记录")
        after, = self.rows(second)
        self.assertEqual((after["plan_id"], after["status"]), (row["plan_id"], "completed"))

    def test_simple_goal_and_other_session_do_not_attach_plan(self):
        harness = self.build(update(steps("in_progress")), max_turns=1)
        self.assertEqual(self.run_agent(harness, "核对工作").status, "max_turns")
        other = self.build(AIMessage(content="你好"), AIMessage(content="你好"))
        self.run_agent(other, "继续", session="b")
        self.run_agent(other, "你好")
        for messages in other.model.calls:
            self.assertNotIn("[当前任务计划]", messages[-1].content)
        row, = self.rows(other)
        self.assertEqual((row["session_id"], row["revision"]), ("a", 2))

    def test_three_batches_reminder_and_no_history_pollution(self):
        two_reads = AIMessage(content="", tool_calls=[call("read_file", {"path": "tests.txt"}, i) for i in ("x","y")])
        harness = self.build(update(steps("in_progress")), two_reads, read("tests.txt", "z"),
                             read("tests.txt", "q"), update(steps("completed")), AIMessage(content="完成"))
        self.run_agent(harness, "检查记录")
        def reminders(messages):
            return any("[进度提醒]" in str(m.content) for m in messages)
        self.assertEqual([reminders(m) for m in harness.model.calls], [False]*4 + [True, False])
        self.assertFalse(reminders(harness.memory.store.recent("a")))

    def test_invalid_update_keeps_plan_and_prompts_for_final_check(self):
        harness = self.build(update(steps("pending")), update(steps("in_progress","in_progress"), "bad"),
                             AIMessage(content="已经完成"), AIMessage(content="还需核对"))
        result = self.run_agent(harness, "核对报告")
        self.assertEqual((result.status, result.stop_reason), ("paused", "unfinished_plan"))
        row, = self.rows(harness)
        self.assertEqual(json.loads(row["todos_json"]), steps("pending"))
        error = harness.model.calls[2][-1]
        self.assertIsInstance(error, ToolMessage)
        self.assertEqual((error.tool_call_id, error.status), ("bad", "error"))
        self.assertIn("最终答复前", harness.model.calls[-1][0].content)

    def test_reminder_survives_reactive_compaction_without_duplicate_tool_calls(self):
        harness = self.build(update(steps("in_progress")),
                             *(read("large.txt", str(i)) for i in range(3)),
                             ContextLengthError("prompt too long"),
                             update(steps("completed")), AIMessage(content="核对完成"))
        (self.root / "large.txt").write_text("证据" * 12000, encoding="utf-8")
        result = self.run_agent(harness, "核对长文件")
        self.assertEqual((result.status, result.turns, result.tool_calls), ("completed", 7, 5))
        for messages in harness.model.calls[4:6]:
            self.assertTrue(any("[进度提醒]" in str(m.content) for m in messages))
        with harness.plans.memory.connect() as db:
            self.assertEqual(db.execute("SELECT count(*) FROM context_outputs").fetchone()[0], 3)

    def test_write_requires_readback_before_marking_plan_done(self):
        harness = self.build(update(steps("in_progress")),
                             invoke("write_file", {"path": "report.md", "content": "证据"}, "save"),
                             update(steps("completed"), "early"), read("report.md", "check"),
                             update(steps("completed")), AIMessage(content="完成"))
        self.assertEqual(self.run_agent(harness, "写报告并核对", answer="yes").status, "completed")
        rejected = harness.model.calls[3][-1]
        self.assertEqual((rejected.tool_call_id, rejected.status), ("early", "error"))
        self.assertIn("请先读回", rejected.content)

    def test_select_between_unfinished_plans_and_reject_stale_update(self):
        harness = self.build(update(steps("in_progress")), update(steps("pending")), max_turns=1)
        self.run_agent(harness, "审查报告")
        self.run_agent(harness, "安排周末行程")
        other = self.build(update(steps("completed")), AIMessage(content="安排好了"))
        self.run_agent(other, "继续", answer="1")
        old, new = self.rows(other)
        self.assertEqual((old["status"], new["status"]), ("paused", "completed"))
        stale = PlanRun("a", new["goal"], new["plan_id"], revision=new["revision"]-1)
        with self.assertRaises(PlanConflict):
            other.plans.save(stale, [Todo(content="覆盖", status="pending")], "active")
        self.assertEqual(self.rows(other)[1]["revision"], new["revision"])

    def test_unverified_file_survives_restart(self):
        first = self.build(update(steps("in_progress")),
                           invoke("write_file", {"path": "report.md", "content": "已写入"}, "write"), max_turns=2)
        self.run_agent(first, "交付并核对报告", answer="yes")
        second = self.build(update(steps("completed"), "early"), read("report.md", "readback"),
                            update(steps("completed")), AIMessage(content="完成"))
        result = self.run_agent(second, "继续")
        self.assertEqual(result.status, "completed")
        self.assertIn("等待读回", second.model.calls[0][-1].content)
        self.assertEqual(second.model.calls[1][-1].status, "error")

