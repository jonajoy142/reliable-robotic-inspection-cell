"""Minimal deterministic behavior-tree tick engine (M19). No external dependencies."""

from __future__ import annotations

from enum import Enum
from typing import Callable, Iterator, Sequence

from task_execution.blackboard import Blackboard


class Status(Enum):
    SUCCESS = "SUCCESS"
    FAILURE = "FAILURE"
    RUNNING = "RUNNING"


class Node:
    def __init__(self, name: str) -> None:
        self.name = name
        self.status: Status | None = None

    def tick(self, bb: Blackboard, trace: list[tuple[str, str]] | None = None) -> Status:
        status = self._tick(bb, trace)
        self.status = status
        if trace is not None:
            trace.append((self.name, status.value))
        return status

    def _tick(self, bb: Blackboard, trace: list[tuple[str, str]] | None) -> Status:
        raise NotImplementedError

    def reset(self) -> None:
        self.status = None


class Condition(Node):
    def __init__(self, name: str, fn: Callable[[Blackboard], bool]) -> None:
        super().__init__(name)
        self._fn = fn

    def _tick(self, bb, trace):
        return Status.SUCCESS if self._fn(bb) else Status.FAILURE


class Action(Node):
    """Synchronous action: ``fn(bb) -> Status``. Exceptions become FAILURE with reason logged."""

    def __init__(self, name: str, fn: Callable[[Blackboard], Status]) -> None:
        super().__init__(name)
        self._fn = fn

    def _tick(self, bb, trace):
        try:
            return self._fn(bb)
        except Exception as exc:  # noqa: BLE001 - deterministic fault capture
            bb.set("last_error", f"{self.name}: {exc!r}")
            return Status.FAILURE


class AsyncAction(Node):
    """Multi-tick action: ``factory(bb)`` returns a generator yielding while RUNNING and
    returning (via ``return Status``) or yielding ``Status.SUCCESS/FAILURE`` when done."""

    def __init__(self, name: str, factory: Callable[[Blackboard], Iterator[Status | None]]) -> None:
        super().__init__(name)
        self._factory = factory
        self._gen: Iterator[Status | None] | None = None

    def _tick(self, bb, trace):
        if self._gen is None:
            self._gen = self._factory(bb)
        try:
            out = next(self._gen)
        except StopIteration as stop:
            self._gen = None
            return stop.value if isinstance(stop.value, Status) else Status.SUCCESS
        except Exception as exc:  # noqa: BLE001
            self._gen = None
            bb.set("last_error", f"{self.name}: {exc!r}")
            return Status.FAILURE
        if out in (Status.SUCCESS, Status.FAILURE):
            self._gen = None
            return out
        return Status.RUNNING

    def reset(self) -> None:
        super().reset()
        self._gen = None


class Composite(Node):
    def __init__(self, name: str, children: Sequence[Node]) -> None:
        super().__init__(name)
        self.children = list(children)
        self._idx = 0

    def reset(self) -> None:
        super().reset()
        self._idx = 0
        for c in self.children:
            c.reset()


class Sequence_(Composite):
    """Runs children in order; fails on first failure; resumes a RUNNING child."""

    def _tick(self, bb, trace):
        while self._idx < len(self.children):
            st = self.children[self._idx].tick(bb, trace)
            if st is Status.RUNNING:
                return st
            if st is Status.FAILURE:
                self._idx = 0
                return st
            self._idx += 1
        self._idx = 0
        return Status.SUCCESS


class Fallback(Composite):
    """Tries children in order until one succeeds (recovery selector)."""

    def _tick(self, bb, trace):
        while self._idx < len(self.children):
            st = self.children[self._idx].tick(bb, trace)
            if st is Status.RUNNING:
                return st
            if st is Status.SUCCESS:
                self._idx = 0
                return st
            self._idx += 1
        self._idx = 0
        return Status.FAILURE


class RetryUntilSuccess(Node):
    """Bounded retry decorator; counter lives on the blackboard under ``counter_key``."""

    def __init__(self, name: str, child: Node, max_attempts: int, counter_key: str) -> None:
        super().__init__(name)
        self.child = child
        self.max_attempts = int(max_attempts)
        self.counter_key = counter_key

    def _tick(self, bb, trace):
        while True:
            st = self.child.tick(bb, trace)
            if st is not Status.FAILURE:
                if st is Status.SUCCESS:
                    bb.set(self.counter_key, 0)
                return st
            if bb.incr(self.counter_key) >= self.max_attempts:
                return Status.FAILURE
            self.child.reset()


def run_tree(root: Node, bb: Blackboard, max_ticks: int = 1000) -> tuple[Status, list[tuple[str, str]]]:
    """Tick ``root`` until it leaves RUNNING; returns final status and node trace."""
    trace: list[tuple[str, str]] = []
    for _ in range(max_ticks):
        st = root.tick(bb, trace)
        if st is not Status.RUNNING:
            return st, trace
    bb.set("last_error", "max_ticks exceeded")
    return Status.FAILURE, trace


Sequence = Sequence_
