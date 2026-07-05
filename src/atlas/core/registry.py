"""PyTorch-style component registry with typed factories.

The goal is plugin extensibility without import-time side effects. A component
registers a name, metadata, and factory. Callers build by name from config.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from typing import Generic, TypeVar


T = TypeVar("T")


@dataclass(frozen=True, slots=True)
class ComponentInfo:
    name: str
    kind: str
    version: str = "0"
    description: str = ""
    aliases: tuple[str, ...] = ()
    tags: tuple[str, ...] = ()
    options_schema: dict | None = None


@dataclass(frozen=True, slots=True)
class _Entry(Generic[T]):
    info: ComponentInfo
    factory: Callable[..., T]
    default_kwargs: dict = field(default_factory=dict)


class Registry(Generic[T]):
    """Name -> component factory registry.

    It supports aliases, metadata introspection, and late construction. This is
    intentionally separate from any one subsystem so retrieval, models,
    evaluators, workflow nodes, and runners can all use the same pattern.
    """

    def __init__(self, kind: str, entries: Iterable[tuple[ComponentInfo, Callable[..., T]]] = ()):
        self.kind = kind
        self._entries: dict[str, _Entry[T]] = {}
        self._aliases: dict[str, str] = {}
        for info, factory in entries:
            self.register(info, factory)

    def register(
        self,
        info: ComponentInfo,
        factory: Callable[..., T],
        *,
        default_kwargs: dict | None = None,
        replace: bool = False,
    ) -> None:
        if not info.name.strip():
            raise ValueError("component name must be non-empty")
        if info.kind != self.kind:
            raise ValueError(f"registry kind {self.kind!r} cannot accept {info.kind!r}")
        names = (info.name, *info.aliases)
        collisions = [name for name in names if name in self._entries or name in self._aliases]
        if collisions and not replace:
            raise ValueError(f"component name/alias already registered: {', '.join(collisions)}")
        if replace:
            self.unregister(info.name, missing_ok=True)
            for alias in info.aliases:
                self._aliases.pop(alias, None)
        self._entries[info.name] = _Entry(info, factory, dict(default_kwargs or {}))
        for alias in info.aliases:
            self._aliases[alias] = info.name

    def unregister(self, name: str, *, missing_ok: bool = False) -> None:
        canonical = self._aliases.get(name, name)
        entry = self._entries.pop(canonical, None)
        if entry is None:
            if missing_ok:
                return
            raise KeyError(name)
        for alias in entry.info.aliases:
            self._aliases.pop(alias, None)

    def names(self) -> tuple[str, ...]:
        return tuple(sorted(self._entries))

    def infos(self) -> tuple[ComponentInfo, ...]:
        return tuple(self._entries[name].info for name in self.names())

    def info(self, name: str) -> ComponentInfo:
        return self._entries[self._canonical(name)].info

    def factory(self, name: str) -> Callable[..., T]:
        return self._entries[self._canonical(name)].factory

    def build(self, name: str, **kwargs) -> T:
        entry = self._entries[self._canonical(name)]
        merged = {**entry.default_kwargs, **kwargs}
        return entry.factory(**merged)

    def _canonical(self, name: str) -> str:
        canonical = self._aliases.get(name, name)
        if canonical not in self._entries:
            raise KeyError(name)
        return canonical

