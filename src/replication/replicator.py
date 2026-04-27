"""Multi-replica write propagation with quorum enforcement.

Coordinates writes across multiple replicas using configurable consistency
levels. Tracks acknowledgments and determines when a write is considered
successful based on the quorum configuration.
"""

from __future__ import annotations

import argparse
import random
import time
from dataclasses import dataclass, field
from typing import Any, Optional

from .consistency import (
    ConsistencyLevel,
    QuorumConfig,
    QuorumTracker,
    check_consistency_possible,
    compute_quorum,
)
from .linearizable import ReadIndexProtocol


@dataclass
class WriteOperation:
    """A write operation being replicated across nodes.

    Attributes:
        op_id: Unique operation identifier.
        key: The key being written.
        value: The value being written.
        quorum: The quorum tracker for this operation.
        start_time: When the operation started.
        completed: Whether the operation has completed.
        success: Whether the operation succeeded.
    """
    op_id: int
    key: str
    value: Any
    quorum: QuorumTracker
    start_time: float = field(default_factory=time.monotonic)
    completed: bool = False
    success: bool = False


@dataclass
class ReadOperation:
    """A read operation with quorum enforcement.

    Attributes:
        op_id: Unique operation identifier.
        key: The key being read.
        quorum: The quorum tracker for this operation.
        values: Values received from different replicas.
        completed: Whether the operation has completed.
        result: The final read result.
    """
    op_id: int
    key: str
    quorum: QuorumTracker
    values: dict[str, Any] = field(default_factory=dict)
    completed: bool = False
    result: Optional[Any] = None


@dataclass
class ReplicaState:
    """Simulated state of a replica node.

    Attributes:
        node_id: Unique identifier.
        data: The replica's local KV data.
        alive: Whether the replica is reachable.
        latency_ms: Simulated network latency.
    """
    node_id: str
    data: dict[str, Any] = field(default_factory=dict)
    alive: bool = True
    latency_ms: int = 10


@dataclass
class Replicator:
    """Coordinates multi-replica reads and writes with quorum enforcement.

    Manages a set of replica nodes and routes operations through them
    with configurable consistency levels.

    Attributes:
        replicas: Map of node IDs to replica states.
        consistency: The default consistency level.
        quorum_config: The computed quorum configuration.
        read_protocol: ReadIndex protocol for linearizable reads.
        next_op_id: Counter for operation IDs.
        stats: Operation statistics.
    """
    replicas: dict[str, ReplicaState] = field(default_factory=dict)
    consistency: ConsistencyLevel = ConsistencyLevel.STRONG
    quorum_config: QuorumConfig = field(init=False)
    read_protocol: ReadIndexProtocol = field(default_factory=ReadIndexProtocol)
    next_op_id: int = 0
    stats: dict[str, int] = field(default_factory=lambda: {
        "writes": 0, "reads": 0, "write_success": 0, "read_success": 0,
        "write_fail": 0, "read_fail": 0,
    })

    def __post_init__(self) -> None:
        self.quorum_config = compute_quorum(self.consistency, len(self.replicas))

    def add_replica(self, node_id: str, latency_ms: int = 10) -> None:
        """Add a replica node.

        Args:
            node_id: Unique identifier for the replica.
            latency_ms: Simulated network latency.
        """
        self.replicas[node_id] = ReplicaState(node_id=node_id, latency_ms=latency_ms)
        self.quorum_config = compute_quorum(self.consistency, len(self.replicas))
        self.read_protocol.cluster_size = len(self.replicas)

    def kill_replica(self, node_id: str) -> bool:
        """Simulate a replica failure.

        Args:
            node_id: ID of the replica to kill.

        Returns:
            True if the replica was found and killed.
        """
        if node_id in self.replicas:
            self.replicas[node_id].alive = False
            return True
        return False

    def revive_replica(self, node_id: str) -> bool:
        """Bring a failed replica back online.

        Args:
            node_id: ID of the replica to revive.

        Returns:
            True if the replica was found and revived.
        """
        if node_id in self.replicas:
            self.replicas[node_id].alive = True
            return True
        return False

    @property
    def live_replicas(self) -> list[str]:
        """List of currently reachable replica IDs."""
        return [nid for nid, r in self.replicas.items() if r.alive]

    def write(self, key: str, value: Any, level: Optional[ConsistencyLevel] = None) -> bool:
        """Execute a quorum write across replicas.

        Args:
            key: The key to write.
            value: The value to write.
            level: Override consistency level (uses default if None).

        Returns:
            True if the write succeeded (quorum achieved).
        """
        level = level or self.consistency
        config = compute_quorum(level, len(self.replicas))
        self.stats["writes"] += 1

        # Check if consistency is achievable
        live = self.live_replicas
        possible, msg = check_consistency_possible(level, len(self.replicas), len(live))
        if not possible:
            self.stats["write_fail"] += 1
            return False

        # Send write to all live replicas, track acks
        tracker = QuorumTracker(required=config.write_quorum, total=len(self.replicas))

        for node_id in live:
            replica = self.replicas[node_id]
            replica.data[key] = value
            tracker.acknowledge(node_id)
            if tracker.is_satisfied:
                break

        if tracker.is_satisfied:
            self.stats["write_success"] += 1
            return True
        else:
            self.stats["write_fail"] += 1
            return False

    def read(self, key: str, level: Optional[ConsistencyLevel] = None) -> Optional[Any]:
        """Execute a quorum read across replicas.

        For strong consistency, reads from a quorum and returns the most
        recent value (highest version). For eventual consistency, reads
        from any single replica.

        Args:
            key: The key to read.
            level: Override consistency level (uses default if None).

        Returns:
            The value, or None if not found or quorum not achieved.
        """
        level = level or self.consistency
        config = compute_quorum(level, len(self.replicas))
        self.stats["reads"] += 1

        live = self.live_replicas
        possible, _ = check_consistency_possible(level, len(self.replicas), len(live))
        if not possible:
            self.stats["read_fail"] += 1
            return None

        # Read from quorum
        tracker = QuorumTracker(required=config.read_quorum, total=len(self.replicas))
        values: list[Any] = []

        for node_id in live:
            replica = self.replicas[node_id]
            if key in replica.data:
                values.append(replica.data[key])
            tracker.acknowledge(node_id)
            if tracker.is_satisfied:
                break

        if tracker.is_satisfied and values:
            self.stats["read_success"] += 1
            return values[-1]  # Return most recent value
        elif tracker.is_satisfied:
            self.stats["read_success"] += 1
            return None  # Key not found
        else:
            self.stats["read_fail"] += 1
            return None

    def get_stats_report(self) -> str:
        """Generate a statistics report.

        Returns:
            Formatted statistics string.
        """
        lines = [
            f"Replication Statistics ({self.consistency.value} consistency)",
            f"  Replicas: {len(self.replicas)} total, {len(self.live_replicas)} live",
            f"  Quorum: W={self.quorum_config.write_quorum}, R={self.quorum_config.read_quorum}",
            f"  Writes: {self.stats['write_success']}/{self.stats['writes']} succeeded",
            f"  Reads:  {self.stats['read_success']}/{self.stats['reads']} succeeded",
        ]
        total_ops = self.stats["writes"] + self.stats["reads"]
        total_success = self.stats["write_success"] + self.stats["read_success"]
        if total_ops > 0:
            lines.append(f"  Success rate: {total_success/total_ops*100:.1f}%")
        return "\n".join(lines)

    def __repr__(self) -> str:
        return (
            f"Replicator(replicas={len(self.replicas)}, live={len(self.live_replicas)}, "
            f"consistency={self.consistency.value})"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Replication demo")
    parser.add_argument("--replicas", type=int, default=3, help="Number of replicas")
    parser.add_argument("--write-quorum", type=int, default=2, help="Write quorum")
    parser.add_argument("--read-quorum", type=int, default=2, help="Read quorum")
    parser.add_argument("--operations", type=int, default=1000, help="Number of operations")
    args = parser.parse_args()

    print(f"=== Replication Demo ({args.replicas} replicas, {args.operations} ops) ===\n")
    replicator = Replicator(consistency=ConsistencyLevel.STRONG)
    for i in range(args.replicas):
        replicator.add_replica(f"node-{i}", latency_ms=random.randint(5, 50))
    print(f"Cluster: {replicator}\nQuorum: W={replicator.quorum_config.write_quorum}, R={replicator.quorum_config.read_quorum}\n")

    random.seed(42)
    for i in range(args.operations):
        key = f"key-{random.randint(0, 50)}"
        if random.random() < 0.66:
            replicator.write(key, f"val-{random.randint(0, 10000)}")
        else:
            replicator.read(key)
    print(replicator.get_stats_report())

    print(f"\n--- Killing node-0 ---")
    replicator.kill_replica("node-0")
    for i in range(100):
        key = f"key-{random.randint(0, 50)}"
        replicator.write(key, f"post-failure-{i}")
        replicator.read(key)
    print(f"\n{replicator.get_stats_report()}")
    possible, msg = check_consistency_possible(ConsistencyLevel.STRONG, args.replicas, len(replicator.live_replicas))
    print(f"\nStrong consistency: {'✓' if possible else '✗'} — {msg}")
