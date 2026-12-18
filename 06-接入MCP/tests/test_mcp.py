"""两个进程内 MCP 服务，使用真实的协议客户端和 LangChain 适配器。"""

import unittest
from dataclasses import replace
from unittest.mock import patch

from fastmcp import Client, FastMCP
from langchain_anthropic.chat_models import convert_to_anthropic_tool

from harness.config import Settings
from harness.mcp import connect_mcp_tools
from harness.tools import ToolExecutor, ToolPolicy, ToolRegistry


def sample_server(label):
    server = FastMCP(label)

    @server.tool
    def lookup(query: str) -> str:
        """Look up a value."""
        return f"{label}: {query}"

    @server.tool
    def extra() -> str:
        """Exercise the MCP tool error path."""
        raise ValueError("sample failure")

    return server


class MCPTests(unittest.TestCase):
    settings = Settings("test", "model", "https://example.invalid",
                        tavily_api_key="test-web", amap_api_key="test-amap")

    def test_discover_all_bind_and_route_same_name(self):
        clients = [Client(sample_server(label)) for label in ("web", "weather")]
        with patch("harness.mcp.connection.Client", side_effect=clients):
            with connect_mcp_tools(self.settings, report=lambda _: None) as tools:
                registry = ToolRegistry(tools)
                self.assertEqual(registry.names(), {"web__lookup", "web__extra", "weather__lookup", "weather__extra"})
                executor = ToolExecutor(registry, ToolPolicy(allowed_tools=registry.names()))
                for label in ("web", "weather"):
                    name = f"{label}__lookup"
                    schema = convert_to_anthropic_tool(registry.get(name))
                    self.assertEqual(schema["name"], name)
                    self.assertIn("query", schema["input_schema"]["required"])
                    result = executor.execute({"id": "call-7", "name": name, "args": {"query": "杭州"}})
                    self.assertEqual(result.message.tool_call_id, "call-7")
                    self.assertIn(f"{label}: 杭州", result.message.content)
                failed = executor.execute({"id": "call-8", "name": "web__extra", "args": {}})
                self.assertEqual((failed.message.tool_call_id, failed.message.status), ("call-8", "error"))

    def test_service_failure_or_missing_key_does_not_disable_other_service(self):
        for key in ("test-web", ""):
            with self.subTest(key_present=bool(key)):
                clients = [Client(sample_server("weather"))]
                if key:
                    clients.insert(0, RuntimeError("discovery failure"))
                logs = []
                with patch("harness.mcp.connection.Client", side_effect=clients):
                    with connect_mcp_tools(replace(self.settings, tavily_api_key=key), logs.append) as tools:
                        self.assertEqual({t.name for t in tools}, {"weather__lookup", "weather__extra"})
                self.assertIn("web", logs[0])
