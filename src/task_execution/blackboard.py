"""Structured blackboard shared by behavior-tree nodes (M19)."""

from __future__ import annotations

from typing import Any


class Blackboard:
    """Key/value store with a write log so every state change is traceable."""

    def __init__(self, **initial: Any) -> None:
        self._data: dict[str, Any] = dict(initial)
        self.log: list[tuple[str, Any]] = []

    def set(self, key: str, value: Any) -> None:
        self._data[key] = value
        self.log.append((key, value))

    def get(self, key: str, default: Any = None) -> Any:
        return self._data.get(key, default)

    def require(self, key: str) -> Any:
        if key not in self._data:
            raise KeyError(f"blackboard key {key!r} not set")
        return self._data[key]

    def has(self, key: str) -> bool:
        return key in self._data

    def incr(self, key: str) -> int:
        n = int(self._data.get(key, 0)) + 1
        self.set(key, n)
        return n

    def snapshot(self) -> dict[str, Any]:
        return dict(self._data)
