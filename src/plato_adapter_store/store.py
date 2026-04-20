"""In-memory store for LoRA adapter versioning and deployment."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Optional


@dataclass(frozen=True)
class Adapter:
    """Represents a LoRA adapter version."""

    name: str
    room: str
    version: str
    quality_score: float
    size_mb: float
    created_at: float
    metadata: dict = field(default_factory=dict)


class AdapterStore:
    """Manages registration, versioning, and deployment of LoRA adapters."""

    def __init__(self) -> None:
        """Initialize an empty adapter store."""
        # Mapping of (name, room, version) -> Adapter
        self._adapters: dict[tuple[str, str, str], Adapter] = {}
        # Mapping of (name, room) -> next version number
        self._version_counters: dict[tuple[str, str], int] = {}
        # Mapping of (name, room) -> deployed version string
        self._deployed: dict[tuple[str, str], str] = {}

    def register(
        self,
        name: str,
        room: str,
        quality_score: float,
        size_mb: float,
        metadata: Optional[dict] = None,
    ) -> Adapter:
        """Register a new adapter and auto-increment its version per room.

        Args:
            name: Adapter name.
            room: Deployment room / environment.
            quality_score: Quality metric (higher is better).
            size_mb: Size of the adapter in megabytes.
            metadata: Optional extra metadata.

        Returns:
            The newly created Adapter instance.
        """
        key = (name, room)
        version_num = self._version_counters.get(key, 0) + 1
        self._version_counters[key] = version_num
        version = f"v{version_num}"

        adapter = Adapter(
            name=name,
            room=room,
            version=version,
            quality_score=float(quality_score),
            size_mb=float(size_mb),
            created_at=time.time(),
            metadata=dict(metadata) if metadata is not None else {},
        )
        self._adapters[(name, room, version)] = adapter
        return adapter

    def deploy(self, name: str, room: str, version: str) -> Optional[Adapter]:
        """Mark an adapter as deployed for a given room.

        Args:
            name: Adapter name.
            room: Deployment room.
            version: Version string (e.g., ``"v1"``).

        Returns:
            The deployed Adapter if found, otherwise ``None``.
        """
        adapter = self._adapters.get((name, room, version))
        if adapter is None:
            return None
        self._deployed[(name, room)] = version
        return adapter

    def undeploy(self, name: str, room: str) -> None:
        """Remove the deployed marker for a room.

        Args:
            name: Adapter name.
            room: Deployment room.
        """
        self._deployed.pop((name, room), None)

    def latest(self, name: str, room: str) -> Optional[Adapter]:
        """Return the latest registered adapter for a room.

        Args:
            name: Adapter name.
            room: Deployment room.

        Returns:
            The most recently registered Adapter, or ``None`` if none exist.
        """
        version_num = self._version_counters.get((name, room), 0)
        if version_num == 0:
            return None
        return self._adapters.get((name, room, f"v{version_num}"))

    def best(self, name: str) -> Optional[Adapter]:
        """Return the highest-quality adapter across all rooms.

        Args:
            name: Adapter name.

        Returns:
            The Adapter with the highest ``quality_score``, or ``None``.
        """
        candidates = [
            adapter
            for adapter in self._adapters.values()
            if adapter.name == name
        ]
        if not candidates:
            return None
        return max(candidates, key=lambda a: a.quality_score)

    def list_adapters(
        self,
        name: Optional[str] = None,
        room: Optional[str] = None,
    ) -> list[Adapter]:
        """List adapters, optionally filtered by name and/or room.

        Args:
            name: Filter by adapter name.
            room: Filter by deployment room.

        Returns:
            A list of matching Adapter instances.
        """
        results = []
        for adapter in self._adapters.values():
            if name is not None and adapter.name != name:
                continue
            if room is not None and adapter.room != room:
                continue
            results.append(adapter)
        return results

    def is_improvement(self, new_score: float, room: str, name: str) -> bool:
        """Check whether *new_score* exceeds the best existing score.

        Args:
            new_score: Proposed quality score.
            room: Deployment room.
            name: Adapter name.

        Returns:
            ``True`` if *new_score* is strictly greater than the current best
            for that name+room combination, or if no adapter exists yet.
        """
        existing = [
            adapter
            for adapter in self._adapters.values()
            if adapter.name == name and adapter.room == room
        ]
        if not existing:
            return True
        best_score = max(adapter.quality_score for adapter in existing)
        return new_score > best_score

    def stats(self) -> dict:
        """Compute aggregate statistics over all adapters.

        Returns:
            Dictionary with keys:
            - ``total_adapters`` (int)
            - ``by_room`` (dict[str, int])
            - ``by_name`` (dict[str, int])
            - ``avg_quality`` (float)
            - ``total_size_mb`` (float)
        """
        adapters = list(self._adapters.values())
        total = len(adapters)
        by_room: dict[str, int] = {}
        by_name: dict[str, int] = {}
        total_quality = 0.0
        total_size = 0.0

        for adapter in adapters:
            by_room[adapter.room] = by_room.get(adapter.room, 0) + 1
            by_name[adapter.name] = by_name.get(adapter.name, 0) + 1
            total_quality += adapter.quality_score
            total_size += adapter.size_mb

        return {
            "total_adapters": total,
            "by_room": by_room,
            "by_name": by_name,
            "avg_quality": total_quality / total if total else 0.0,
            "total_size_mb": total_size,
        }
