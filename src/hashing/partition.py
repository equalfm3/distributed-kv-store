"""Key-to-node mapping and rebalancing for the distributed KV store.

Manages the partition map that assigns key ranges to nodes. Handles
node joins and departures by computing the minimal set of keys that
need to migrate, ensuring O(K/N) disruption.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from .consistent_hash import ConsistentHashRing


@dataclass
class KeyMigration:
    """Describes a key migration during rebalancing.

    Attributes:
        key: The key being migrated.
        from_node: The node the key is moving from.
        to_node: The node the key is moving to.
    """
    key: str
    from_node: str
    to_node: str

    def __repr__(self) -> str:
        return f"Migrate({self.key!r}: {self.from_node} → {self.to_node})"


@dataclass
class PartitionMap:
    """Maps keys to nodes using consistent hashing with rebalancing support.

    Tracks the current assignment of keys to nodes and computes migration
    plans when nodes join or leave the cluster.

    Attributes:
        ring: The underlying consistent hash ring.
        num_replicas: Number of replicas per key.
        key_assignments: Current key-to-primary-node mapping.
    """
    ring: ConsistentHashRing = field(default_factory=lambda: ConsistentHashRing(num_vnodes=150))
    num_replicas: int = 3
    key_assignments: dict[str, str] = field(default_factory=dict)

    def add_node(self, node_id: str) -> list[KeyMigration]:
        """Add a node and compute the migration plan.

        Records current assignments, adds the node, then identifies
        which keys need to move to the new node.

        Args:
            node_id: ID of the node to add.

        Returns:
            List of key migrations needed.
        """
        before = dict(self.key_assignments)
        self.ring.add_node(node_id)

        migrations: list[KeyMigration] = []
        for key, old_node in before.items():
            new_node = self.ring.get_node(key)
            if new_node and new_node != old_node:
                migrations.append(KeyMigration(key=key, from_node=old_node, to_node=new_node))
                self.key_assignments[key] = new_node

        return migrations

    def remove_node(self, node_id: str) -> list[KeyMigration]:
        """Remove a node and compute the migration plan.

        Records current assignments, removes the node, then identifies
        which keys need to move to other nodes.

        Args:
            node_id: ID of the node to remove.

        Returns:
            List of key migrations needed.
        """
        before = dict(self.key_assignments)
        self.ring.remove_node(node_id)

        migrations: list[KeyMigration] = []
        for key, old_node in before.items():
            if old_node == node_id:
                new_node = self.ring.get_node(key)
                if new_node:
                    migrations.append(KeyMigration(key=key, from_node=old_node, to_node=new_node))
                    self.key_assignments[key] = new_node

        return migrations

    def assign_key(self, key: str) -> Optional[str]:
        """Assign a key to a node using the hash ring.

        Args:
            key: The key to assign.

        Returns:
            The assigned node ID, or None if the ring is empty.
        """
        node = self.ring.get_node(key)
        if node:
            self.key_assignments[key] = node
        return node

    def get_replicas(self, key: str) -> list[str]:
        """Get the replica nodes for a key.

        Args:
            key: The key to look up.

        Returns:
            List of node IDs holding replicas of this key.
        """
        return self.ring.get_replica_nodes(key, self.num_replicas)

    def get_node_keys(self, node_id: str) -> list[str]:
        """Get all keys assigned to a specific node.

        Args:
            node_id: The node to query.

        Returns:
            List of keys assigned to this node.
        """
        return [k for k, v in self.key_assignments.items() if v == node_id]

    def get_balance_stats(self) -> dict[str, int]:
        """Get the number of keys per node.

        Returns:
            Dictionary mapping node IDs to key counts.
        """
        stats: dict[str, int] = {}
        for node in self.ring.node_vnodes:
            stats[node] = 0
        for node in self.key_assignments.values():
            stats[node] = stats.get(node, 0) + 1
        return stats

    def rebalance_report(self, migrations: list[KeyMigration]) -> str:
        """Generate a human-readable rebalancing report.

        Args:
            migrations: List of key migrations.

        Returns:
            Formatted report string.
        """
        if not migrations:
            return "No migrations needed."

        lines = [f"Rebalancing: {len(migrations)} key(s) to migrate"]
        by_target: dict[str, int] = {}
        for m in migrations:
            by_target[m.to_node] = by_target.get(m.to_node, 0) + 1

        for node, count in sorted(by_target.items()):
            lines.append(f"  → {node}: {count} keys incoming")

        total_keys = len(self.key_assignments)
        if total_keys > 0:
            pct = len(migrations) / total_keys * 100
            lines.append(f"  Disruption: {pct:.1f}% of keys moved")

        return "\n".join(lines)


if __name__ == "__main__":
    print("=== Partition Map Demo ===\n")

    pmap = PartitionMap(num_replicas=3)

    # Add initial nodes
    for i in range(3):
        pmap.ring.add_node(f"node-{i}")
    print(f"Initial cluster: {pmap.ring.num_physical_nodes} nodes\n")

    # Assign keys
    for i in range(1000):
        pmap.assign_key(f"user:{i}")

    stats = pmap.get_balance_stats()
    print("Key distribution:")
    for node, count in sorted(stats.items()):
        print(f"  {node}: {count} keys")

    # Add a new node
    print(f"\n--- Adding node-3 ---")
    migrations = pmap.add_node("node-3")
    print(pmap.rebalance_report(migrations))

    stats = pmap.get_balance_stats()
    print("\nNew distribution:")
    for node, count in sorted(stats.items()):
        print(f"  {node}: {count} keys")

    # Remove a node
    print(f"\n--- Removing node-1 ---")
    migrations = pmap.remove_node("node-1")
    print(pmap.rebalance_report(migrations))

    stats = pmap.get_balance_stats()
    print("\nFinal distribution:")
    for node, count in sorted(stats.items()):
        print(f"  {node}: {count} keys")

    # Show replicas for a key
    print(f"\nReplicas for 'user:42': {pmap.get_replicas('user:42')}")
