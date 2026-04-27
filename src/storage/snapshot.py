"""State machine snapshots for Raft log compaction.

Snapshots capture the complete state of the KV store at a specific log index,
allowing the Raft log to be truncated. This prevents unbounded log growth
while preserving the ability to bring new or lagging nodes up to date.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Any, Optional

from .kv_store import KVStore


@dataclass
class Snapshot:
    """A point-in-time snapshot of the KV store state.

    Attributes:
        last_included_index: The log index of the last entry included in this snapshot.
        last_included_term: The term of the last entry included in this snapshot.
        data: Serialized state machine data.
        created_at: Timestamp when the snapshot was created.
        size_bytes: Approximate size of the snapshot in bytes.
    """
    last_included_index: int
    last_included_term: int
    data: dict[str, Any]
    created_at: float = field(default_factory=time.monotonic)
    size_bytes: int = 0

    def __post_init__(self) -> None:
        if self.size_bytes == 0:
            self.size_bytes = len(json.dumps(self.data, default=str))


@dataclass
class SnapshotManager:
    """Manages snapshot creation, storage, and restoration.

    Implements a simple snapshot policy: create a snapshot when the log
    exceeds a configurable threshold. Only the most recent snapshot is kept.

    Attributes:
        store: The KV store to snapshot.
        snapshot_threshold: Number of log entries before triggering a snapshot.
        current_snapshot: The most recent snapshot (if any).
        snapshot_count: Total number of snapshots created.
    """
    store: KVStore
    snapshot_threshold: int = 1000
    current_snapshot: Optional[Snapshot] = None
    snapshot_count: int = 0

    def should_snapshot(self, log_size: int) -> bool:
        """Check if a snapshot should be created based on log size.

        Args:
            log_size: Current number of entries in the Raft log.

        Returns:
            True if the log exceeds the snapshot threshold.
        """
        last_index = 0
        if self.current_snapshot:
            last_index = self.current_snapshot.last_included_index
        return (log_size - last_index) >= self.snapshot_threshold

    def create_snapshot(self, last_index: int, last_term: int) -> Snapshot:
        """Create a snapshot of the current store state.

        Args:
            last_index: The log index up to which the snapshot covers.
            last_term: The term of the entry at last_index.

        Returns:
            The newly created snapshot.
        """
        data = self.store.get_snapshot_data()
        snapshot = Snapshot(
            last_included_index=last_index,
            last_included_term=last_term,
            data=data,
        )
        self.current_snapshot = snapshot
        self.snapshot_count += 1
        return snapshot

    def restore_snapshot(self, snapshot: Snapshot) -> None:
        """Restore the store from a snapshot.

        Used when a lagging node receives a snapshot from the leader
        instead of individual log entries.

        Args:
            snapshot: The snapshot to restore from.
        """
        self.store.restore_from_snapshot(snapshot.data)
        self.current_snapshot = snapshot

    def get_install_snapshot_data(self) -> Optional[dict[str, Any]]:
        """Get snapshot data for sending to a lagging follower.

        Returns:
            Dictionary with snapshot metadata and data, or None if no snapshot exists.
        """
        if self.current_snapshot is None:
            return None

        return {
            "last_included_index": self.current_snapshot.last_included_index,
            "last_included_term": self.current_snapshot.last_included_term,
            "data": self.current_snapshot.data,
        }

    def receive_snapshot(self, snapshot_data: dict[str, Any]) -> Snapshot:
        """Receive and install a snapshot from the leader.

        Args:
            snapshot_data: Snapshot data received from the leader.

        Returns:
            The installed snapshot.
        """
        snapshot = Snapshot(
            last_included_index=snapshot_data["last_included_index"],
            last_included_term=snapshot_data["last_included_term"],
            data=snapshot_data["data"],
        )
        self.restore_snapshot(snapshot)
        return snapshot

    def compact_log_entries(self, log_entries: list[Any], snapshot: Snapshot) -> list[Any]:
        """Remove log entries that are covered by the snapshot.

        Args:
            log_entries: The current log entries.
            snapshot: The snapshot covering earlier entries.

        Returns:
            Trimmed log entries (only those after the snapshot).
        """
        return [e for e in log_entries if hasattr(e, 'index') and e.index > snapshot.last_included_index]

    def __repr__(self) -> str:
        snap_info = "none"
        if self.current_snapshot:
            snap_info = (
                f"index={self.current_snapshot.last_included_index}, "
                f"size={self.current_snapshot.size_bytes}B"
            )
        return f"SnapshotManager(snapshot={snap_info}, total_created={self.snapshot_count})"


if __name__ == "__main__":
    print("=== Snapshot Manager Demo ===\n")

    store = KVStore(node_id="node-0")

    # Populate the store
    for i in range(100):
        store.put(f"key-{i}", f"value-{i}", term=1)
    print(f"Store: {store}")

    # Create snapshot manager
    mgr = SnapshotManager(store=store, snapshot_threshold=50)
    print(f"Manager: {mgr}")

    # Check if snapshot needed
    print(f"\nShould snapshot (log_size=100): {mgr.should_snapshot(100)}")

    # Create snapshot
    snapshot = mgr.create_snapshot(last_index=100, last_term=1)
    print(f"Created snapshot: index={snapshot.last_included_index}, "
          f"term={snapshot.last_included_term}, size={snapshot.size_bytes}B")
    print(f"Manager: {mgr}")

    # Simulate sending snapshot to a new node
    print("\n--- Restoring snapshot on new node ---")
    new_store = KVStore(node_id="node-3")
    new_mgr = SnapshotManager(store=new_store)

    install_data = mgr.get_install_snapshot_data()
    if install_data:
        new_mgr.receive_snapshot(install_data)
        print(f"New store: {new_store}")
        print(f"Keys match: {set(store.keys()) == set(new_store.keys())}")

        # Verify data
        mismatches = 0
        for key in store.keys():
            if store.get(key).value != new_store.get(key).value:
                mismatches += 1
        print(f"Data mismatches: {mismatches}")
