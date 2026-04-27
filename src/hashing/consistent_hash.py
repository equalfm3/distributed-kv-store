"""Consistent hash ring with virtual nodes for data partitioning.

Maps both keys and nodes onto a circular hash space. Each physical node
gets multiple virtual nodes (vnodes) for better load distribution. Adding
or removing a node only moves O(K/N) keys.
"""

from __future__ import annotations

import argparse
import hashlib
from bisect import bisect_right, insort
from collections import Counter
from dataclasses import dataclass, field
from typing import Optional


HASH_SPACE = 2**32  # 32-bit hash space


def hash_key(key: str) -> int:
    """Hash a key to a position on the ring using MD5.

    Args:
        key: The string to hash.

    Returns:
        An integer in [0, 2^32).
    """
    digest = hashlib.md5(key.encode()).hexdigest()
    return int(digest, 16) % HASH_SPACE


@dataclass
class VirtualNode:
    """A virtual node on the hash ring.

    Attributes:
        physical_node: The physical node this vnode belongs to.
        vnode_index: The index of this virtual node.
        position: Position on the hash ring [0, 2^32).
    """
    physical_node: str
    vnode_index: int
    position: int

    def __lt__(self, other: VirtualNode) -> bool:
        return self.position < other.position


@dataclass
class ConsistentHashRing:
    """Consistent hash ring with virtual nodes.

    Provides O(log V*N) key lookup where V is vnodes per node and N is
    the number of physical nodes. Adding/removing a node moves only
    ~K/N keys where K is the total number of keys.

    Attributes:
        num_vnodes: Number of virtual nodes per physical node.
        ring: Sorted list of virtual nodes by position.
        positions: Sorted list of hash positions for binary search.
        node_vnodes: Mapping from physical node to its virtual nodes.
    """
    num_vnodes: int = 150
    ring: list[VirtualNode] = field(default_factory=list)
    positions: list[int] = field(default_factory=list)
    node_vnodes: dict[str, list[VirtualNode]] = field(default_factory=dict)

    def add_node(self, node_id: str) -> list[VirtualNode]:
        """Add a physical node to the ring with virtual nodes.

        Args:
            node_id: Unique identifier for the physical node.

        Returns:
            List of virtual nodes created for this physical node.
        """
        if node_id in self.node_vnodes:
            return self.node_vnodes[node_id]

        vnodes: list[VirtualNode] = []
        for i in range(self.num_vnodes):
            position = hash_key(f"{node_id}:{i}")
            vnode = VirtualNode(physical_node=node_id, vnode_index=i, position=position)
            vnodes.append(vnode)
            insort(self.ring, vnode)
            insort(self.positions, position)

        self.node_vnodes[node_id] = vnodes
        return vnodes

    def remove_node(self, node_id: str) -> list[VirtualNode]:
        """Remove a physical node and all its virtual nodes from the ring.

        Args:
            node_id: ID of the node to remove.

        Returns:
            List of virtual nodes that were removed.
        """
        if node_id not in self.node_vnodes:
            return []

        removed = self.node_vnodes.pop(node_id)
        removed_positions = {v.position for v in removed}
        self.ring = [v for v in self.ring if v.position not in removed_positions]
        self.positions = [p for p in self.positions if p not in removed_positions]
        return removed

    def get_node(self, key: str) -> Optional[str]:
        """Find the physical node responsible for a key.

        Hashes the key and walks clockwise on the ring to find the first
        virtual node, then returns its physical node.

        Args:
            key: The key to look up.

        Returns:
            The physical node ID, or None if the ring is empty.
        """
        if not self.ring:
            return None

        pos = hash_key(key)
        idx = bisect_right(self.positions, pos)
        if idx >= len(self.positions):
            idx = 0  # Wrap around the ring
        return self.ring[idx].physical_node

    def get_replica_nodes(self, key: str, num_replicas: int) -> list[str]:
        """Find the N distinct physical nodes responsible for a key.

        Walks clockwise from the key's position, collecting distinct
        physical nodes until num_replicas are found.

        Args:
            key: The key to look up.
            num_replicas: Number of distinct physical nodes to return.

        Returns:
            List of physical node IDs (may be shorter if fewer nodes exist).
        """
        if not self.ring:
            return []

        pos = hash_key(key)
        idx = bisect_right(self.positions, pos)
        nodes: list[str] = []
        seen: set[str] = set()

        for i in range(len(self.ring)):
            vnode = self.ring[(idx + i) % len(self.ring)]
            if vnode.physical_node not in seen:
                nodes.append(vnode.physical_node)
                seen.add(vnode.physical_node)
                if len(nodes) >= num_replicas:
                    break

        return nodes

    def get_key_distribution(self, keys: list[str]) -> dict[str, int]:
        """Compute the distribution of keys across physical nodes.

        Args:
            keys: List of keys to distribute.

        Returns:
            Dictionary mapping node IDs to key counts.
        """
        distribution: Counter[str] = Counter()
        for key in keys:
            node = self.get_node(key)
            if node:
                distribution[node] += 1
        return dict(distribution)

    def compute_disruption(self, keys: list[str], added_node: str) -> tuple[int, int]:
        """Compute how many keys move when a node is added.

        Args:
            keys: List of keys currently in the system.
            added_node: ID of the node being added.

        Returns:
            Tuple of (keys_moved, total_keys).
        """
        # Record current assignments
        before = {key: self.get_node(key) for key in keys}

        # Add the new node
        self.add_node(added_node)

        # Count keys that moved
        moved = sum(1 for key in keys if self.get_node(key) != before[key])

        return moved, len(keys)

    @property
    def num_physical_nodes(self) -> int:
        """Number of physical nodes on the ring."""
        return len(self.node_vnodes)

    @property
    def num_total_vnodes(self) -> int:
        """Total number of virtual nodes on the ring."""
        return len(self.ring)

    def __repr__(self) -> str:
        return (
            f"ConsistentHashRing(physical_nodes={self.num_physical_nodes}, "
            f"vnodes_per_node={self.num_vnodes}, total_vnodes={self.num_total_vnodes})"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Consistent hash ring demo")
    parser.add_argument("--nodes", type=int, default=5, help="Number of physical nodes")
    parser.add_argument("--vnodes", type=int, default=150, help="Virtual nodes per physical node")
    parser.add_argument("--keys", type=int, default=10000, help="Number of keys to distribute")
    args = parser.parse_args()

    ring = ConsistentHashRing(num_vnodes=args.vnodes)

    # Add nodes
    for i in range(args.nodes):
        ring.add_node(f"node-{i}")
    print(f"Ring: {ring}\n")

    # Distribute keys
    keys = [f"key-{i}" for i in range(args.keys)]
    dist = ring.get_key_distribution(keys)

    print(f"Key distribution across {args.nodes} nodes ({args.keys} keys):")
    ideal = args.keys / args.nodes
    for node_id in sorted(dist.keys()):
        count = dist[node_id]
        pct = count / args.keys * 100
        deviation = abs(count - ideal) / ideal * 100
        print(f"  {node_id}: {count:>6} keys ({pct:.1f}%, deviation: {deviation:.1f}%)")

    # Show replica placement
    print(f"\nReplica placement for 'user:42' (3 replicas):")
    replicas = ring.get_replica_nodes("user:42", 3)
    for i, node in enumerate(replicas):
        role = "primary" if i == 0 else f"replica-{i}"
        print(f"  {role}: {node}")

    # Measure disruption when adding a node
    print(f"\n--- Adding node-{args.nodes} ---")
    moved, total = ring.compute_disruption(keys, f"node-{args.nodes}")
    expected = total / (args.nodes + 1)
    print(f"Keys moved: {moved}/{total} ({moved/total*100:.1f}%)")
    print(f"Expected (ideal): {expected:.0f} ({expected/total*100:.1f}%)")
    print(f"Disruption ratio: {moved/expected:.2f}x ideal")
