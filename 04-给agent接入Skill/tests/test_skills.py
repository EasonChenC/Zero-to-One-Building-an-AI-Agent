import tempfile
import unittest
from pathlib import Path

from harness.skills import SkillLoader, SkillRegistry
from harness.skills.acquisition import Verification, decide_acquisition
from harness.tools import ToolRegistry, build_skill_tools


class SkillTests(unittest.TestCase):
    def test_discover_keeps_body_lazy_and_loads_on_request(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "skills"
            path = root / "demo" / "SKILL.md"
            path.parent.mkdir(parents=True)
            path.write_text("---\nname: demo\ndescription: demo workflow\n---\n\n# Steps\n", encoding="utf-8")
            registry = SkillRegistry(SkillLoader().discover(root))
            self.assertEqual(registry.summaries(), [{"name": "demo", "description": "demo workflow"}])
            self.assertIn("# Steps", registry.load("demo"))

    def test_skill_tools_are_registered_with_the_tool_registry(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "skills"
            skills = SkillRegistry()
            registry = ToolRegistry(build_skill_tools(skills, root))
            registry.get("create_skill").invoke({
                "name": "demo",
                "description": "demo workflow",
                "instructions": "1. verify",
            })
            self.assertIn("demo", skills.names())
            self.assertIn("1. verify", skills.load("demo"))

    def test_success_is_only_the_entry_to_acquisition(self):
        verification = Verification(True, ("test passed",), "test")
        decision = decide_acquisition(
            task_status="completed",
            verification=verification,
            reusable=True,
            novel=True,
            existing_skill=False,
            safe_to_persist=True,
        )
        self.assertEqual(decision.action, "create")
        self.assertEqual(
            decide_acquisition(
                task_status="completed",
                verification=Verification(False),
                reusable=True,
                novel=True,
                existing_skill=False,
                safe_to_persist=True,
            ).action,
            "skip",
        )


if __name__ == "__main__":
    unittest.main()
