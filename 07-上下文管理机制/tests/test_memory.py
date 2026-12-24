"""用真实 SQLite 和离线模型验证重启、跨会话召回和整理失败重试。"""

import io
import json
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from langchain_core.messages import AIMessage, HumanMessage

from harness.config import Settings
from harness.memory import Consolidator, RetrievalGate
from harness.memory import MemoryManager
from harness.state import SessionState
from main import build_harness
from test_harness import FakeModel, call


def reply(data):
    return AIMessage(content=json.dumps(data, ensure_ascii=False))


class MemoryTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.store = MemoryManager(self.root)

    def harness(self, agent, helper, interval=6):
        settings = Settings("test", "agent", "https://example.invalid", memory_model="small",
                            memory_interval=interval)
        with patch("main.PROJECT_DIR", self.root), patch("main.HarnessModelClient.claude", return_value=agent), patch("main.HarnessModelClient.deepseek", return_value=helper):
            harness = build_harness(settings)
        self.assertIs(harness.memory.gate.primary, helper)
        return harness

    def test_save_restart_and_cross_session_recall(self):
        note = "用户喜欢手冲咖啡"
        first = self.harness(FakeModel(
            AIMessage(content="", tool_calls=[call("save_note", {"content": note})]), AIMessage(content="记好了")
        ), FakeModel(reply({"retrieve": False})))
        first.run_task("记住我的饮品偏好", session=SessionState(session_id="a"), output_fn=lambda _: None)
        self.assertIn(note, (self.root / "MEMORY.md").read_text(encoding="utf-8"))

        agent = FakeModel(AIMessage(content="接着说"), AIMessage(content="咖啡"))
        second = self.harness(agent, FakeModel(reply({"retrieve": False}), reply({"retrieve": True})))
        second.run_task("继续", session=SessionState(session_id="a"), output_fn=lambda _: None)
        self.assertEqual([m.type for m in agent.calls[0]], ["human", "ai", "tool", "ai", "human"])
        second.run_task("咖啡", session=SessionState(session_id="b"), output_fn=lambda _: None)
        self.assertEqual(len(agent.calls[1]), 1)
        self.assertIn(note, agent.calls[1][0].content)
        self.assertEqual(self.store.recent("b")[0].content, "咖啡")

    def test_consolidation_retries_without_duplicate_history_or_partial_writes(self):
        data = {"facts": ["部署在本地"], "episode": "完成架构评审", "occurred_at": "2026-12-10"}
        skip = reply({"retrieve": False})
        helper = FakeModel(skip, skip, reply({"facts": ["错误的部分结果"]}), skip, reply(data))
        agent = FakeModel(*(AIMessage(content="收到") for _ in range(3)))
        harness = self.harness(agent, helper, interval=2)
        logs = []
        for goal in ("准备", "完成架构评审"):
            harness.run_task(goal, output_fn=logs.append)
        self.assertEqual(len(self.store.pending(harness.session.session_id, 6)), 2)
        self.assertTrue(any("下轮重试" in line for line in logs))
        harness.run_task("继续", output_fn=logs.append)
        self.assertEqual(len(self.store.pending(harness.session.session_id, 6)), 1)
        self.assertIn("部署在本地", self.store.search("部署"))
        self.assertIn("2026-12-10", self.store.search("架构"))
        self.assertNotIn("错误的部分结果", self.store.export_path.read_text(encoding="utf-8"))

    def test_failed_database_write_rolls_back_facts_index_and_processed_marker(self):
        self.store.append_turn("a", [HumanMessage(content="评审")], completed=True)
        with self.store.connect() as db:
            db.execute("""CREATE TRIGGER fail BEFORE INSERT ON episodes
                          BEGIN SELECT RAISE(ABORT, 'test'); END""")
        worker = Consolidator(self.store, FakeModel(reply({"facts": ["本地部署"], "episode": "评审结束"})), 1)
        with self.assertRaises(sqlite3.IntegrityError):
            worker.run("a")
        self.assertEqual(len(self.store.pending("a", 1)), 1)
        self.assertEqual(self.store.search("部署"), "")
        with self.store.connect() as db:
            self.assertEqual(db.execute("SELECT COUNT(*) FROM facts_fts").fetchone()[0], 0)

    def test_recall_and_complete_turn_window(self):
        self.store.save_note("Orion 使用 SQLite")
        for i in range(7):
            self.store.append_turn("a", [HumanMessage(content=str(i)), AIMessage(content="好")], completed=True)
        agent = FakeModel(AIMessage(content="SQLite"))
        harness = self.harness(agent, FakeModel(reply({"retrieve": True})), interval=20)
        harness.run_task("Orion 用什么库？", session=SessionState(session_id="a"), output_fn=lambda _: None)
        self.assertEqual(agent.calls[0][0].content, "1")
        self.assertIn("Orion 使用 SQLite", agent.calls[0][-1].content)

    def test_jev_request_and_decisions(self):
        gate = RetrievalGate("test-key", FakeModel(*(reply({"retrieve": "invalid"}) for _ in range(4))))
        for score, expected in [(0.1, ""), (0.9, "继续"), (0.5, "继续"), (False, "继续")]:
            body = {"answers": {"needs_memory": {"type": "noul", "noul": score}}}
            with self.subTest(score=score), patch("harness.model.urlopen",
                    return_value=io.BytesIO(json.dumps(body).encode())) as send:
                self.assertEqual(gate.query("继续", [HumanMessage(content="Orion")]), expected)
                request = send.call_args.args[0]
                payload = json.loads(request.data)
                self.assertEqual(request.full_url, "https://api.typesafe.ai/v1/systemone")
                self.assertEqual(request.get_header("Authorization"), "Bearer test-key")
                self.assertEqual(payload["model"], "jev-latest")
                self.assertEqual(payload["questions"]["needs_memory"]["type"], "noul")
                self.assertEqual(payload["state"]["最近对话"][0]["text"], "Orion")

    def test_jev_falls_back_to_original_query(self):
        with patch("harness.model.urlopen", side_effect=TimeoutError) as send:
            self.assertEqual(RetrievalGate("").query("咖啡", []), "咖啡")
            send.assert_not_called()
            self.assertEqual(RetrievalGate("key").query("咖啡", []), "咖啡")
            send.assert_called_once()
