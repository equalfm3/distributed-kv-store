"""Consistency level enforcement for the distributed KV store.

Implements configurable consistency levels (strong, eventual, quorum) by
computing the required write and read quorum sizes. Enforces the W + R > N
invariant for strong consistency.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum
from typing import Optional


class ConsistencyLevel(Enum):
    """Available consistency levels for read and write operations."""
    STRONG = "strong"
    QUORUM = "quorum"
    EVENTUAL = "eventual"
    READ_OPTIMIZED = "read_optimized"
    WRITE_OPTIMIZED = "write_optimized"


@dataclass
class QuorumConfig:
    """Quorum configuration for a specific consistency level.

    Attributes:
        write_quorum: Number of replicas that must acknowledge a write.
        read_quorum: Number of replicas that must respond to a read.
        total_replicas: Total number of replicas.
        level: The consistency level this config represents.
    """
    write_quorum: int
    read_quorum: int
    total_replicas: int
    level: ConsistencyLevel

    @property
    def is_strongly_consistent(self) -> bool:
        """Check if this configuration provides strong consistency.

        Strong consistency requires W + R > N, ensuring any read quorum
        overlaps with any write quorum.
        """
        return self.write_quorum + self.read_quorum > self.total_replicas

    @property
    def can_tolerate_failures(self) -> int:
        """Maximum number of replica failures that can be tolerated for writes."""
        return self.total_replicas - self.write_quorum

    def validate(self) -> tuple[bool, str]:
        """Validate the quorum configuration.

        Returns:
            Tuple of (is_valid, error_message).
        """
        if self.write_quorum < 1:
            return False, "Write quorum must be at least 1"
        if self.read_quorum < 1:
            return False, "Read quorum must be at least 1"
        if self.write_quorum > self.total_replicas:
            return False, f"Write quorum ({self.write_quorum}) exceeds replicas ({self.total_replicas})"
        if self.read_quorum > self.total_replicas:
            return False, f"Read quorum ({self.read_quorum}) exceeds replicas ({self.total_replicas})"
        return True, ""


def compute_quorum(level: ConsistencyLevel, num_replicas: int) -> QuorumConfig:
    """Compute the quorum sizes for a given consistency level.

    Args:
        level: The desired consistency level.
        num_replicas: Total number of replicas.

    Returns:
        QuorumConfig with the appropriate write and read quorum sizes.
    """
    if num_replicas < 1:
        return QuorumConfig(write_quorum=0, read_quorum=0, total_replicas=0, level=level)

    if level == ConsistencyLevel.STRONG:
        # Majority quorum for both reads and writes
        w = math.ceil(num_replicas / 2) + (0 if num_replicas % 2 == 1 else 0)
        w = num_replicas // 2 + 1
        r = num_replicas // 2 + 1
        return QuorumConfig(write_quorum=w, read_quorum=r, total_replicas=num_replicas, level=level)

    elif level == ConsistencyLevel.QUORUM:
        # Same as strong — majority quorum
        w = num_replicas // 2 + 1
        r = num_replicas // 2 + 1
        return QuorumConfig(write_quorum=w, read_quorum=r, total_replicas=num_replicas, level=level)

    elif level == ConsistencyLevel.READ_OPTIMIZED:
        # Write to all, read from one
        return QuorumConfig(write_quorum=num_replicas, read_quorum=1, total_replicas=num_replicas, level=level)

    elif level == ConsistencyLevel.WRITE_OPTIMIZED:
        # Write to one, read from all
        return QuorumConfig(write_quorum=1, read_quorum=num_replicas, total_replicas=num_replicas, level=level)

    else:  # EVENTUAL
        return QuorumConfig(write_quorum=1, read_quorum=1, total_replicas=num_replicas, level=level)


@dataclass
class QuorumTracker:
    """Tracks acknowledgments for a quorum-based operation.

    Used to determine when enough replicas have responded to satisfy
    the quorum requirement.

    Attributes:
        required: Number of acknowledgments required.
        total: Total number of replicas.
        acks: Set of replica IDs that have acknowledged.
        nacks: Set of replica IDs that have rejected.
    """
    required: int
    total: int
    acks: set[str] = None  # type: ignore[assignment]
    nacks: set[str] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.acks is None:
            self.acks = set()
        if self.nacks is None:
            self.nacks = set()

    def acknowledge(self, replica_id: str) -> bool:
        """Record an acknowledgment from a replica.

        Args:
            replica_id: ID of the acknowledging replica.

        Returns:
            True if the quorum is now satisfied.
        """
        self.acks.add(replica_id)
        return self.is_satisfied

    def reject(self, replica_id: str) -> bool:
        """Record a rejection from a replica.

        Args:
            replica_id: ID of the rejecting replica.

        Returns:
            True if the quorum can no longer be satisfied.
        """
        self.nacks.add(replica_id)
        return self.is_failed

    @property
    def is_satisfied(self) -> bool:
        """Whether enough acknowledgments have been received."""
        return len(self.acks) >= self.required

    @property
    def is_failed(self) -> bool:
        """Whether too many rejections make the quorum impossible."""
        remaining = self.total - len(self.acks) - len(self.nacks)
        return len(self.acks) + remaining < self.required

    @property
    def pending(self) -> int:
        """Number of replicas that haven't responded yet."""
        return self.total - len(self.acks) - len(self.nacks)

    def __repr__(self) -> str:
        return (
            f"QuorumTracker(acks={len(self.acks)}/{self.required}, "
            f"nacks={len(self.nacks)}, pending={self.pending})"
        )


def check_consistency_possible(
    level: ConsistencyLevel, num_replicas: int, live_replicas: int
) -> tuple[bool, str]:
    """Check if the requested consistency level is achievable.

    Args:
        level: The desired consistency level.
        num_replicas: Total number of replicas configured.
        live_replicas: Number of currently reachable replicas.

    Returns:
        Tuple of (is_possible, explanation).
    """
    config = compute_quorum(level, num_replicas)

    if live_replicas < config.write_quorum:
        return False, (
            f"Cannot satisfy {level.value} writes: need {config.write_quorum} "
            f"replicas but only {live_replicas} are live"
        )

    if live_replicas < config.read_quorum:
        return False, (
            f"Cannot satisfy {level.value} reads: need {config.read_quorum} "
            f"replicas but only {live_replicas} are live"
        )

    return True, f"{level.value} consistency achievable with {live_replicas}/{num_replicas} live replicas"


if __name__ == "__main__":
    print("=== Consistency Level Demo ===\n")

    num_replicas = 5
    print(f"Cluster: {num_replicas} replicas\n")

    # Show quorum configs for each level
    print(f"{'Level':<20} {'W':>3} {'R':>3} {'W+R>N':>6} {'Fault Tolerance':>16}")
    print("-" * 55)
    for level in ConsistencyLevel:
        config = compute_quorum(level, num_replicas)
        strong = "✓" if config.is_strongly_consistent else "✗"
        print(f"{level.value:<20} {config.write_quorum:>3} {config.read_quorum:>3} "
              f"{strong:>6} {config.can_tolerate_failures:>16}")

    # Quorum tracker demo
    print("\n--- Quorum Tracker ---")
    tracker = QuorumTracker(required=3, total=5)
    print(f"Initial: {tracker}")

    for i in range(5):
        satisfied = tracker.acknowledge(f"node-{i}")
        print(f"  ACK from node-{i}: {tracker} (satisfied={satisfied})")
        if satisfied:
            break

    # Check consistency with failures
    print("\n--- Consistency with Failures ---")
    for live in range(5, 0, -1):
        for level in [ConsistencyLevel.STRONG, ConsistencyLevel.EVENTUAL]:
            possible, msg = check_consistency_possible(level, num_replicas, live)
            status = "✓" if possible else "✗"
            print(f"  {status} {live} live: {msg}")
