# Agent实践：给 Agent 接入连通世界的钥匙——MCP


> GitHub 项目地址：https://github.com/EasonChenC/Zero-to-One-Building-an-AI-Agent

本文对应的完整代码都在上面的 GitHub 项目中，可以边读边对照源码运行。

笔者创建了这个开源项目 Zero-to-One-Building-an-AI-Agent，把构造 Agent 的每一个功能都拆分成一个对应的章节：每一章不仅介绍该知识点的概念内容，还会实现对应的项目代码，并在项目中扩展实现相应功能，让你真正看到这项能力在智能体中如何发挥作用。

在前面的章节中，我们已经给 Agent 加上了文件工具、Skill 和长期记忆。比如现在告诉它“我是一名 Java 程序员”，它就可以记住这件事，在之后的长期对话中它同时也拥有这份记忆；它也可以加载对应的 Skill，按 Skill 规则来实现任务，同时也能够调用工具读取文件。

但如果我们想让 Agent 查看一下最近的天气，了解一下最近发生了什么新闻呢？

很显然目前我们的 Agent 无法做到这些，智能体本身并没有预测天气，以及搜索最近新闻相关的能力，而如何将外部服务的工具接入智能体就是 MCP 所要解决的问题。

![Agent 手边只有文件工具、Skill 和长期记忆，想查天气、看新闻要过 MCP 这座桥](assets/mcp-intro.svg)

## 一、Agent 为什么需要 MCP

MCP 的全称是 Model Context Protocol，中文一般叫**模型上下文协议**。它约定了一套应用与外部服务交换工具和上下文的方式。当智能体接入MCP之后，它就能够发现并接入外部服务的工具，这样智能体就拥有了调用外部工具的能力。

那 Agent 已经会调用工具了，为什么还要接入 MCP 呢？

比如我们定义了一个读取本地文件的工具，这个工具实际上就是一个 Python 函数，我们把这个工具的名称、描述和参数告诉模型，这样模型就知道当下拥有这个工具，在需要的时候就会去使用这个工具。但是查看天气，了解新闻这些功能是在别人的服务端上，我们没有办法把这些功能内嵌成智能体本身的能力，因此这就需要MCP来连通外部系统服务端，获取具体的工具内容。

**模型的工具调用解决“这一步想调用什么”，MCP 解决“智能体怎样发现并调用外部服务提供的能力”。**

![Function Calling 在决策层决定调哪个工具，MCP 在协议层把请求送到外部工具并送回结果](assets/mcp-protocol.png)

## 二、MCP 的三个角色与三类能力

MCP 一共有三个角色：

- **Host（宿主应用）**：用户直接使用的应用，比如本项目的 Agent。它管理客户端，决定向模型开放哪些工具。
- **Client（客户端）**：Host 中负责通信的组件。每个 Client 连接一个 Server，发现它提供的能力，并发送请求、接收结果。
- **Server（服务端）**：向 Client 提供工具、资源或提示模板的程序，可以在本地运行，也可以部署在远程。

![MCP 三层角色：Host 内的多个 Client 各连接一个 Server，Server 通过 Tools、Resources、Prompts 对外提供能力](assets/mcp-roles-v2.png)

MCP 服务端可以按需提供三类能力：

- **Tools（工具）**：执行操作，比如搜索文档。
- **Resources（资源）**：提供可读取的内容，比如一份项目说明。
- **Prompts（提示模板）**：提供可复用的提示词，比如代码审查模板。

## 三、MCP 怎样发现和调用工具

当 MCP 进行初始化的时候，客户端会获取到对应服务端可以调用的工具的名称，描述等信息，记录到工具列表中，这些外部的工具和本地我们定义的工具在模型看来都是一样的，没有什么区别。当 Agent 需要使用对应工具的时候，也和本地工具一样直接调用即可，MCP 使用了 RPC 通信协议，具体的调用细节都封装到了内部，因此我们也可以像调用本地工具一样直接调用外部服务。

![MCP 搜索的两个阶段，从发现工具到按调用 ID 回传搜索结果](assets/mcp-call.svg)

以使用初始化握手的 MCP 协议版本为例，Client 先发 `initialize`，双方确认协议版本与能力，再由 Client 发出 `notifications/initialized`。这些消息由 SDK 处理。客户端请求服务端返回工具的相关信息 `tools/list`：返回的每项工具定义都包含名称、用途和描述输入参数的 JSON Schema。因此我们无需关心工具的内部具体实现细节，只需要拿到工具的相关信息，就能够调用。

![Client 与 Server 的初始化握手和 tools/list 工具发现时序](assets/mcp-initialize-list.svg)

当模型选中要调用的远程服务工具后，MCP Client 通过 `tools/call` 把工具名和参数发给 Server。图中这次搜索涉及两个不同的 ID，有不同的用途。

- **当 Client 调用 MCP Server 时，传 MCP 请求 ID（例：`42`）。** Client 在 JSON-RPC 请求的顶层填写 `"id": 42`，工具名和参数放在 `params` 中。Server 回复这次请求时也带上 `"id": 42`，Client 根据这个 MCP 请求匹配对应的响应。这个 ID 通常由 MCP SDK 管理。
- **当 Client 将执行结果返回给模型时，传模型给出的工具调用 ID（例：`call_7`）。** 这个 ID 用来匹配模型发起的是哪一次工具调用，这样就可以把结果写到对应的工具消息里。

![模型调用 call_7 和 MCP 请求 42 的发送与回传路径](assets/mcp-id-pairs.svg)



## 四、Agent 接入 MCP 实战

如果用户问“杭州明天会下雨吗？再帮我找一下最近关于西湖景区的新闻”，这时就需要智能体拥有联网搜索和查询天气的功能，本章使用下面两个 MCP 服务。

| 用户需要什么 | 连接哪个 MCP Server | 给工具什么参数 | 从结果里取什么 |
| --- | --- | --- | --- |
| 查近期新闻或网页 | Tavily Search，项目别名 `web` | 搜索词 `query`；若工具声明支持，再传新闻类别、时间范围和结果数 | 标题、摘要、来源 URL，以及可用的发布日期 |
| 查国内城市天气 | 高德地图 MCP，项目别名 `weather` | `city`，例如“杭州市”或行政区划代码 `330100` | 从 `forecasts` 中选目标城市、目标日期的预报，提取天气和温度 |

这里 MCP 的接入使用的是 LangChain 框架里的 `MCPAdapter`。**`MCPAdapter` 是 LangChain 提供的适配器，它把远程服务公开的工具包装成智能体能注册、模型能选择的 LangChain 工具对象。**

以“查杭州明天的天气”为例，具体调用远程 MCP 服务的过程如下图所示：

![杭州天气查询流程：启动时发现和注册天气工具，提问后携带城市参数调用高德并返回目标日期的预报](assets/mcp-weather-query.svg)

这里注意，当使用外部 MCP 服务的时候，通常都需要获取到对应服务的密钥，这个密钥可以去对应系统官网获取。例如联网搜索使用 Tavily 账号的 API Key；天气使用高德开放平台的 Web 服务 Key，需要密钥来确认账号有对应 MCP 服务的访问权限。将两个值分别配置到本章的本地 `.env` 中即可使用。

```dotenv
TAVILY_API_KEY=
AMAP_API_KEY=
```

以下代码是具体的连接 MCP 的操作代码，它分别打印两个服务的工具名称和参数，不会执行搜索或天气查询。

```python
import asyncio
import os
from urllib.parse import urlencode

from dotenv import load_dotenv
from langchain.mcp import MCPAdapter


async def discover(alias, endpoint, key_param, env_name):
    key = os.getenv(env_name)
    if not key:
        print(f"{alias} 跳过：未配置 {env_name}")
        return

    url = endpoint + "?" + urlencode({key_param: key})
    try:
        async with MCPAdapter(url) as adapter:
            for tool in await adapter.list_tools():
                print(alias, tool.name, tool.args)
    except Exception as exc:
        # 请求地址含密钥，终端只输出服务别名和错误类型。
        print(f"{alias} 发现失败：{type(exc).__name__}")


async def main():
    load_dotenv(".env")
    await discover("web", "https://mcp.tavily.com/mcp/", "tavilyApiKey", "TAVILY_API_KEY")
    await discover("weather", "https://mcp.amap.com/mcp", "key", "AMAP_API_KEY")


if __name__ == "__main__":
    asyncio.run(main())
```

## 五、运行效果

在接入 MCP 启动助手 Agent 之后，先看终端最上方的两行日志。本次运行中，`web` 注册了 5 个工具，`weather` 注册了 15 个工具。这说明助手已经拿到了两个 MCP 的工具目录。

### 5.1 查询福州当天的天气

我在终端输入“今天福州的天气如何？”，Agent 通过调用天气 MCP 查询得到“今天”是演示当天的 12 月 17 日，助手给出的回答是福州有小雨，白天 15°C、夜间 13°C，并据此提醒出门带伞。

![终端演示：助手回答福州天气，状态行显示两次模型请求和一次工具调用](assets/demo-fuzhou-weather.png)

注意末尾的输出“模型请求：2 次，工具调用：1 次”。第一轮模型请求输出需要进行工具调用；Harness 架构开始执行工具，把结果放回对话；第二轮模型拿到工具调用结果然后生成我们看到的天气答复。这正好对应前面章节介绍的 Agent Loop。

### 5.2 给出一个网址，让 Agent 概括页面内容

再试一个不同的任务：把 GitHub 上 `datawhalechina/deepagents-in-action` 的仓库地址发给助手，问“这个网页是什么内容？”。这次我给出了目标页面，让模型去搜索这个链接的内容，这就需要用到搜索 MCP。

![终端演示：助手按课程概述、核心主题和技术栈整理 GitHub 项目内容](assets/demo-github-page.png)

如上图所示，智能体成功获取到项目内容，将这个仓库概括为 Deep Agents 实战课程，再列出任务规划、子 Agent 协作、长期记忆和 MCP 工具集成等主题。

## 本章小结

回到开头的问题：Agent 已经会调用本地函数，为什么还需要 MCP？

你会发现接入高德和 Tavily MCP 后，我们可以沿用已有的工具调用流程，把天气查询和网页检索交给各自的服务，无需关心对应的实现细节。由它们的服务端声明自己能做什么、需要哪些参数，智能体的 Harness 只需要负责发现、注册和执行即可。这样我们的智能体就能连通世界上各种服务端，它不再只是一个本地使用的工具，此刻也同时拥有了连通世界的钥匙。

