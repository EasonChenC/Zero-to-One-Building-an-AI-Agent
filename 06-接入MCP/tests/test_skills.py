import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from harness.config import Settings
from harness.memory import MemoryManager
from harness.skills import SkillLoader, SkillRegistry
from harness.tools import ToolRegistry, build_skill_tools
from main import build_harness


class SkillTests(unittest.TestCase):
    def test_code_review_skill_is_discoverable(self):
        project_root = Path(__file__).resolve().parents[1]
        registry = SkillRegistry(SkillLoader().discover(project_root / "skills"))
        skill = registry.get("code-review")
        self.assertIsNotNone(skill)
        self.assertIn("search_files", registry.load("code-review"))

    def test_application_wires_code_review_and_only_load_skill_tool(self):
        settings = Settings(
            api_key="test-key",
            model="test-model",
            endpoint="https://api.anthropic.com/v1/messages",
        )
        with tempfile.TemporaryDirectory() as directory, patch("main.HarnessModelClient.claude"):
            with patch("main.MemoryManager", return_value=MemoryManager(Path(directory))):
                harness = build_harness(settings)
        tool_names = harness.executor.registry.names()
        self.assertIn("load_skill", tool_names)
        self.assertNotIn("create_skill", tool_names)
        self.assertNotIn("update_skill", tool_names)
        self.assertIn("- code-review：", harness.system_prompt)

    def test_discover_keeps_body_lazy_and_loads_on_request(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "skills"
            path = root / "demo" / "SKILL.md"
            path.parent.mkdir(parents=True)
            path.write_text("---\nname: demo\ndescription: demo workflow\n---\n\n# Steps\n", encoding="utf-8")
            registry = SkillRegistry(SkillLoader().discover(root))
            self.assertEqual(registry.summaries(), [{"name": "demo", "description": "demo workflow"}])
            self.assertIn("# Steps", registry.load("demo"))

    def test_load_skill_tool_is_registered_with_the_tool_registry(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "skills"
            path = root / "demo" / "SKILL.md"
            path.parent.mkdir(parents=True)
            path.write_text("---\nname: demo\ndescription: demo workflow\n---\n\n1. verify\n", encoding="utf-8")
            skills = SkillRegistry(SkillLoader().discover(root))
            registry = ToolRegistry(build_skill_tools(skills))
            self.assertIn("load_skill", registry.names())
            self.assertEqual(registry.get("load_skill").invoke({"name": "demo"}), "已加载 Skill：demo\n\n1. verify")
            self.assertNotIn("create_skill", registry.names())
            self.assertNotIn("update_skill", registry.names())


if __name__ == "__main__":
    unittest.main()
