"""把 MCP 服务发现的工具接入同步的工具执行器。"""

from collections.abc import Callable, Iterator
from contextlib import ExitStack, contextmanager
from functools import partial
from urllib.parse import urlencode

from anyio.from_thread import BlockingPortal, start_blocking_portal
from fastmcp import Client
from fastmcp.client.transports import StreamableHttpTransport
from langchain.mcp import MCPAdapter
from langchain_core.tools import StructuredTool

from ..config import Settings


def _sync_tool(tool: StructuredTool, alias: str, portal: BlockingPortal) -> StructuredTool:
    # MCPAdapter 的 coroutine 持有原始服务端名称；前缀仅用于本地注册和模型调用。
    async_call = tool.coroutine
    if async_call is None:
        raise ValueError(f"MCP 工具缺少异步调用入口：{tool.name}")

    def invoke(**arguments):
        return portal.call(partial(async_call, **arguments))

    return tool.model_copy(update={"name": f"{alias}__{tool.name}", "func": invoke})


@contextmanager
def connect_mcp_tools(settings: Settings, report: Callable[[str], None] = print) -> Iterator[list[StructuredTool]]:
    """每个服务独立连接，连接在 CLI 生命周期内复用，退出时按逆序关闭。"""
    services = [
        ("web", "TAVILY_API_KEY", settings.tavily_api_key, "https://mcp.tavily.com/mcp/"),
        ("weather", "AMAP_API_KEY", settings.amap_api_key, "https://mcp.amap.com/mcp"),
    ]
    tools = []
    with start_blocking_portal() as portal, ExitStack() as connections:
        for alias, variable, key, endpoint in services:
            if not key:
                report(f"[MCP] {alias} 已跳过：未配置 {variable}。")
                continue
            try:
                if alias == "web":
                    transport = StreamableHttpTransport(endpoint, headers={"Authorization": f"Bearer {key}"})
                else:
                    transport = StreamableHttpTransport(endpoint + "?" + urlencode({"key": key}))
                adapter = MCPAdapter(Client(transport, init_timeout=15, timeout=45))
                with ExitStack() as service:
                    service.enter_context(portal.wrap_async_context_manager(adapter))
                    discovered = portal.call(adapter.list_tools)
                    registered = [_sync_tool(tool, alias, portal) for tool in discovered]
                    connections.enter_context(service.pop_all())
            except Exception as exc:
                # 不输出异常正文，第三方 HTTP 异常可能包含带密钥的完整 URL。
                report(f"[MCP] {alias} 连接或发现失败（{type(exc).__name__}）。")
                continue
            tools.extend(registered)
            report(f"[MCP] {alias} 已注册 {len(registered)} 个工具。")
        yield tools
