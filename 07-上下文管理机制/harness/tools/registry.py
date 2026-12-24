"""工具注册表。"""

from __future__ import annotations

from typing import Any, Iterable

from ..registry import NamedRegistry


class ToolRegistry(NamedRegistry[Any]):
    """只负责发现工具，工具权限和执行由其他组件负责。"""

    pass
