"""可复用的命名对象注册器。"""

from __future__ import annotations

from typing import Any, Generic, Iterable, TypeVar


ItemT = TypeVar("ItemT")


class NamedRegistry(Generic[ItemT]):
    """按对象的 ``name`` 属性管理一组对象。"""

    def __init__(self, items: Iterable[ItemT] = ()):
        self._items: dict[str, ItemT] = {}
        for item in items:
            self.register(item)

    def register(self, item: ItemT) -> None:
        name = getattr(item, "name", "")
        if not isinstance(name, str) or not name.strip():
            raise ValueError("可注册对象必须有非空 name。")
        if name in self._items:
            raise ValueError(f"名称已存在：{name}")
        self._items[name] = item

    def replace(self, item: ItemT) -> None:
        """替换同名对象，用于文件内容更新后的内存索引同步。"""
        name = getattr(item, "name", "")
        if name not in self._items:
            raise KeyError(f"名称不存在：{name}")
        self._items[name] = item

    def get(self, name: str) -> ItemT | None:
        return self._items.get(name)

    def all(self) -> list[ItemT]:
        return list(self._items.values())

    def names(self) -> frozenset[str]:
        return frozenset(self._items)

    def summaries(self) -> list[dict[str, Any]]:
        return [
            {"name": getattr(item, "name"), "description": getattr(item, "description", "")}
            for item in self._items.values()
        ]
