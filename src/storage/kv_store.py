"""In-memory key-value store — the Raft state machine.

This is the state machine that Raft consensus protects. All operations
(PUT, GET, DELETE) are applied through the Raft log, ensuring that all
nodes converge to the same state.
"""

from __future__ import annotations

import argparse
import time
from dataclasses import dataclass, field
from typing import Any, Optional


@dataclass
class KVEntry:
    """A single key-value entry with metadata.

    Attributes:
        key: The entry key.
        value: The entry value.
        version: Monotonically increasing version number.
        timestamp: Time of last modification (simulated).
        term: Raft term when this entry was last written.
    """
    key: str
    value: Any
    version: int = 1
    timestamp: float = 0.0
    term: int = 0


@dataclass
class KVResult:
    """Result of a KV operation.

    Attributes:
        success: Whether the operation succeeded.
        key: The key involved.
        value: The value (for GET operations).
        version: The version after the operation.
        error: Error message if the operation failed.
    """
    success: bool
    key: str
    value: Any = None
    version: int = 0
    error: str = ""


@dataclass
class KVStore:
    """In-memory key-value store serving as the Raft state machine.

    Supports PUT, GET, DELETE, and CAS (compare-and-swap) operations.
    All mutations are applied through the Raft log to ensure consistency.

    Attributes:
        data: The key-value data.
        version_counter: Global version counter for ordering.
        op_count: Total number of operations applied.
        node_id: ID of the node this store belongs to.
    """
    data: dict[str, KVEntry] = field(default_factory=dict)
    version_counter: int = 0
    op_count: int = 0
    node_id: str = "local"

    def _next_version(self) -> int:
        """Get the next version number."""
        self.version_counter += 1
        return self.version_counter

    def put(self, key: str, value: Any, term: int = 0) -> KVResult:
        """Store a key-value pair.

        Args:
            key: The key to store.
            value: The value to associate with the key.
            term: The Raft term of this operation.

        Returns:
            Result of the PUT operation.
        """
        version = self._next_version()
        self.data[key] = KVEntry(
            key=key,
            value=value,
            version=version,
            timestamp=time.monotonic(),
            term=term,
        )
        self.op_count += 1
        return KVResult(success=True, key=key, value=value, version=version)

    def get(self, key: str) -> KVResult:
        """Retrieve a value by key.

        Args:
            key: The key to look up.

        Returns:
            Result containing the value, or an error if not found.
        """
        self.op_count += 1
        entry = self.data.get(key)
        if entry is None:
            return KVResult(success=False, key=key, error="key not found")
        return KVResult(success=True, key=key, value=entry.value, version=entry.version)

    def delete(self, key: str) -> KVResult:
        """Delete a key-value pair.

        Args:
            key: The key to delete.

        Returns:
            Result of the DELETE operation.
        """
        self.op_count += 1
        if key in self.data:
            entry = self.data.pop(key)
            return KVResult(success=True, key=key, value=entry.value, version=entry.version)
        return KVResult(success=False, key=key, error="key not found")

    def compare_and_swap(self, key: str, expected_version: int, new_value: Any, term: int = 0) -> KVResult:
        """Atomic compare-and-swap operation.

        Only updates the value if the current version matches expected_version.

        Args:
            key: The key to update.
            expected_version: The version the caller expects.
            new_value: The new value to set.
            term: The Raft term of this operation.

        Returns:
            Result of the CAS operation.
        """
        self.op_count += 1
        entry = self.data.get(key)
        if entry is None:
            return KVResult(success=False, key=key, error="key not found")
        if entry.version != expected_version:
            return KVResult(
                success=False, key=key, value=entry.value, version=entry.version,
                error=f"version mismatch: expected {expected_version}, got {entry.version}",
            )
        version = self._next_version()
        entry.value = new_value
        entry.version = version
        entry.timestamp = time.monotonic()
        entry.term = term
        return KVResult(success=True, key=key, value=new_value, version=version)

    def apply_command(self, command: str, key: str, value: Any = None, term: int = 0) -> KVResult:
        """Apply a state machine command from the Raft log.

        Args:
            command: The operation type (PUT, GET, DELETE).
            key: The key for the operation.
            value: The value for PUT operations.
            term: The Raft term.

        Returns:
            Result of the operation.
        """
        if command == "PUT":
            return self.put(key, value, term)
        elif command == "GET":
            return self.get(key)
        elif command == "DELETE":
            return self.delete(key)
        else:
            return KVResult(success=False, key=key, error=f"unknown command: {command}")

    def get_snapshot_data(self) -> dict[str, Any]:
        """Get a serializable snapshot of the store state.

        Returns:
            Dictionary containing all key-value data and metadata.
        """
        return {
            "data": {
                k: {"value": e.value, "version": e.version, "term": e.term}
                for k, e in self.data.items()
            },
            "version_counter": self.version_counter,
            "op_count": self.op_count,
        }

    def restore_from_snapshot(self, snapshot: dict[str, Any]) -> None:
        """Restore the store from a snapshot.

        Args:
            snapshot: Snapshot data from get_snapshot_data().
        """
        self.data.clear()
        for key, entry_data in snapshot.get("data", {}).items():
            self.data[key] = KVEntry(
                key=key,
                value=entry_data["value"],
                version=entry_data["version"],
                term=entry_data.get("term", 0),
            )
        self.version_counter = snapshot.get("version_counter", 0)
        self.op_count = snapshot.get("op_count", 0)

    @property
    def size(self) -> int:
        """Number of keys in the store."""
        return len(self.data)

    def keys(self) -> list[str]:
        """Get all keys in the store."""
        return list(self.data.keys())

    def __repr__(self) -> str:
        return f"KVStore(node={self.node_id}, keys={self.size}, ops={self.op_count})"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="KV store demo")
    parser.add_argument("--nodes", type=int, default=3, help="Number of simulated nodes")
    parser.add_argument("--consistency", type=str, default="strong", help="Consistency level")
    parser.add_argument("--operations", type=int, default=100, help="Number of operations")
    args = parser.parse_args()

    print(f"=== KV Store Demo ({args.consistency} consistency, {args.operations} ops) ===\n")

    # Create stores for each node
    stores = [KVStore(node_id=f"node-{i}") for i in range(args.nodes)]
    leader = stores[0]

    # Simulate operations
    import random
    random.seed(42)

    for i in range(args.operations):
        op = random.choice(["PUT", "PUT", "PUT", "GET", "DELETE"])
        key = f"key-{random.randint(0, 20)}"

        if op == "PUT":
            value = f"val-{random.randint(0, 1000)}"
            result = leader.apply_command("PUT", key, value, term=1)
            # Replicate to followers
            for follower in stores[1:]:
                follower.apply_command("PUT", key, value, term=1)
        elif op == "GET":
            result = leader.apply_command("GET", key)
        else:
            result = leader.apply_command("DELETE", key)
            for follower in stores[1:]:
                follower.apply_command("DELETE", key)

    # Report
    print("Store states:")
    for store in stores:
        print(f"  {store}")

    # Verify consistency
    leader_keys = set(leader.keys())
    all_consistent = True
    for store in stores[1:]:
        if set(store.keys()) != leader_keys:
            all_consistent = False
            break
        for key in leader_keys:
            if leader.get(key).value != store.get(key).value:
                all_consistent = False
                break

    print(f"\nConsistency check: {'PASS ✓' if all_consistent else 'FAIL ✗'}")
    print(f"Keys in store: {leader.size}")

    # Show some values
    print("\nSample entries:")
    for key in sorted(leader.keys())[:5]:
        result = leader.get(key)
        print(f"  {key} = {result.value} (v{result.version})")
