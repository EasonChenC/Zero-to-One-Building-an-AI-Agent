"""基于 LangChain AIMessage 的模型客户端。"""

from __future__ import annotations

import json
from http.client import HTTPException
from urllib.request import Request, urlopen
from typing import Any, Protocol, Sequence

from langchain_core.messages import AIMessage, BaseMessage, SystemMessage

from .config import Settings


class ModelError(RuntimeError):
    """模型通信或响应格式不符合要求。"""


class ContextLengthError(ModelError):
    """服务端明确返回输入超过上下文窗口。"""


class ModelClient(Protocol):
    """任务循环只依赖这个接口，便于替换真实模型和测试模型。"""

    def generate(self, messages: Sequence[BaseMessage], system_prompt: str) -> AIMessage:
        ...


def message_to_text(content: Any) -> str:
    """把 AIMessage 的字符串或内容块转换为可展示文本。"""
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        return "".join(item.get("text", "") for item in content if isinstance(item, dict) and item.get("type") == "text").strip()
    return ""


class HarnessModelClient:
    """统一封装主模型、记忆模型和备用判断模型的调用。"""

    def __init__(self, model, provider: str):
        self._model = model
        self.provider = provider

    @classmethod
    def claude(cls, settings: Settings, tools: Sequence[Any] = ()):
        from langchain_anthropic import ChatAnthropic

        base_url = settings.endpoint.removesuffix("/v1/messages").removesuffix("/messages")
        model = ChatAnthropic(
            model_name=settings.model, max_tokens_to_sample=settings.max_tokens,
            timeout=settings.timeout_seconds, max_retries=0,
            api_key=settings.api_key, base_url=base_url,
        )
        return cls(model.bind_tools(list(tools)) if tools else model, "Claude")

    @classmethod
    def deepseek(cls, settings: Settings):
        from langchain_deepseek import ChatDeepSeek

        model = None
        if settings.deepseek_api_key:
            model = ChatDeepSeek(
                model=settings.memory_model, api_key=settings.deepseek_api_key,
                api_base=settings.deepseek_base_url, timeout=settings.timeout_seconds,
                max_retries=0, max_tokens=settings.max_tokens,
            )
        return cls(model, "DeepSeek")

    def generate(self, messages: Sequence[BaseMessage], system_prompt: str) -> AIMessage:
        if self._model is None:
            raise ModelError("请配置 DEEPSEEK_API_KEY。")
        try:
            response = self._model.invoke([SystemMessage(content=system_prompt), *messages])
            if not isinstance(response, AIMessage):
                raise ModelError("模型未返回 AIMessage。")
            return response
        except ModelError:
            raise
        except Exception as exc:
            body = getattr(exc, "body", None)
            error = body.get("error", body) if isinstance(body, dict) else {}
            if isinstance(error, dict):
                code = error.get("code") or error.get("type")
                detail = str(error.get("message", "")).lower()
                if code == "context_length_exceeded" or any(fragment in detail for fragment in (
                    "prompt is too long", "maximum context length", "context window exceeded",
                )):
                    raise ContextLengthError(f"{self.provider} 报告输入超出上下文窗口。") from exc
            raise ModelError(f"{self.provider} 请求失败：{type(exc).__name__}") from exc

    @staticmethod
    def jev_probability(api_key: str, state: dict) -> float:
        payload = {
            "model": "jev-latest",
            "state": state,
            "questions": {"needs_memory": {
                "type": "noul",
                "instructions": "回答当前请求需要查询最近对话中尚未提供的用户偏好、项目决定或历史事件。",
            }},
        }
        try:
            request = Request(
                "https://api.typesafe.ai/v1/systemone",
                data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
                headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            )
            with urlopen(request, timeout=5) as response:
                answer = json.load(response)["answers"]["needs_memory"]
            probability = answer["noul"]
            if answer["type"] != "noul" or type(probability) not in (int, float) or not 0 <= probability <= 1:
                raise ValueError("无效的 Jev 概率。")
            return probability
        except (OSError, HTTPException, KeyError, TypeError, ValueError) as exc:
            raise ModelError("Jev 判断失败。") from exc
