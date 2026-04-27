"""Linearizable read implementation using the ReadIndex protocol.

Linearizability guarantees that every read returns the value of the most
recent completed write. The ReadIndex protocol achieves this without
committing reads through the Raft log, by confirming leadership and
waiting for the state machine to catch up.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Optional


class ReadState(Enum):
    """States of a linearizable read request."""
    PENDING_LEADERSHIP = "pending_leadership"
    PENDING_APPLY = "pending_apply"
    COMPLETED = "completed"
    FAILED = "failed"


@dataclass
class ReadRequest:
    """A linearizable read request tracked through the ReadIndex protocol.

    Attributes:
        request_id: Unique identifier for this read request.
        key: The key to read.
        read_index: The commit index at the time of the request.
        state: Current state of the read request.
        result: The read result (set when completed).
        created_at: Timestamp when the request was created.
        leadership_confirmed: Whether the leader has confirmed its authority.
        heartbeat_acks: Number of heartbeat acknowledgments received.
        required_acks: Number of acks needed to confirm leadership.
    """
    request_id: str
    key: str
    read_index: int = 0
    state: ReadState = ReadState.PENDING_LEADERSHIP
    result: Optional[Any] = None
    created_at: float = field(default_factory=time.monotonic)
    leadership_confirmed: bool = False
    heartbeat_acks: int = 0
    required_acks: int = 0

    @property
    def is_complete(self) -> bool:
        """Whether the read has completed (successfully or with failure)."""
        return self.state in (ReadState.COMPLETED, ReadState.FAILED)


@dataclass
class ReadIndexProtocol:
    """Implements the ReadIndex protocol for linearizable reads.

    The protocol works in three steps:
    1. Record the current commit index as the read index
    2. Confirm leadership by sending heartbeats to a majority
    3. Wait for the state machine to apply all entries up to read_index
    4. Serve the read from the state machine

    This avoids committing reads through the Raft log while still
    guaranteeing linearizability.

    Attributes:
        pending_reads: Map of request_id to pending read requests.
        completed_reads: List of completed read results.
        cluster_size: Number of nodes in the cluster.
        total_reads: Total number of reads processed.
        linearizable_reads: Number of reads served with linearizable guarantee.
    """
    pending_reads: dict[str, ReadRequest] = field(default_factory=dict)
    completed_reads: list[tuple[str, Any]] = field(default_factory=list)
    cluster_size: int = 3
    total_reads: int = 0
    linearizable_reads: int = 0

    def _next_request_id(self) -> str:
        """Generate a unique request ID."""
        self.total_reads += 1
        return f"read-{self.total_reads}"

    def begin_read(self, key: str, current_commit_index: int) -> ReadRequest:
        """Start a linearizable read request.

        Records the current commit index and initiates leadership confirmation.

        Args:
            key: The key to read.
            current_commit_index: The leader's current commit index.

        Returns:
            The new read request.
        """
        request_id = self._next_request_id()
        required_acks = self.cluster_size // 2  # Need majority (excluding self)

        request = ReadRequest(
            request_id=request_id,
            key=key,
            read_index=current_commit_index,
            required_acks=required_acks,
        )
        self.pending_reads[request_id] = request
        return request

    def receive_heartbeat_ack(self, request_id: str) -> bool:
        """Record a heartbeat acknowledgment for leadership confirmation.

        Args:
            request_id: The read request being confirmed.

        Returns:
            True if leadership is now confirmed (majority acked).
        """
        request = self.pending_reads.get(request_id)
        if request is None or request.leadership_confirmed:
            return False

        request.heartbeat_acks += 1
        if request.heartbeat_acks >= request.required_acks:
            request.leadership_confirmed = True
            request.state = ReadState.PENDING_APPLY
            return True
        return False

    def try_complete_read(
        self, request_id: str, last_applied: int, read_fn: Any
    ) -> Optional[Any]:
        """Try to complete a read if the state machine has caught up.

        Args:
            request_id: The read request to complete.
            last_applied: The state machine's last applied index.
            read_fn: Callable that reads the value from the state machine.

        Returns:
            The read value if completed, None if still waiting.
        """
        request = self.pending_reads.get(request_id)
        if request is None:
            return None

        if not request.leadership_confirmed:
            return None

        if last_applied >= request.read_index:
            # State machine has caught up — serve the read
            value = read_fn(request.key)
            request.result = value
            request.state = ReadState.COMPLETED
            self.linearizable_reads += 1
            self.completed_reads.append((request.key, value))
            del self.pending_reads[request_id]
            return value

        return None

    def fail_read(self, request_id: str, reason: str) -> None:
        """Mark a read request as failed.

        Args:
            request_id: The read request that failed.
            reason: The reason for failure.
        """
        request = self.pending_reads.get(request_id)
        if request:
            request.state = ReadState.FAILED
            request.result = f"ERROR: {reason}"
            del self.pending_reads[request_id]

    def fail_all_pending(self, reason: str) -> int:
        """Fail all pending reads (e.g., when leadership is lost).

        Args:
            reason: The reason for failure.

        Returns:
            Number of reads failed.
        """
        count = len(self.pending_reads)
        for request_id in list(self.pending_reads.keys()):
            self.fail_read(request_id, reason)
        return count

    @property
    def num_pending(self) -> int:
        """Number of pending read requests."""
        return len(self.pending_reads)

    def __repr__(self) -> str:
        return (
            f"ReadIndexProtocol(pending={self.num_pending}, "
            f"total={self.total_reads}, linearizable={self.linearizable_reads})"
        )


def simulate_linearizable_read(
    cluster_size: int = 5,
    commit_index: int = 42,
    last_applied: int = 40,
) -> None:
    """Simulate the ReadIndex protocol step by step.

    Args:
        cluster_size: Number of nodes in the cluster.
        commit_index: Leader's current commit index.
        last_applied: State machine's last applied index.
    """
    protocol = ReadIndexProtocol(cluster_size=cluster_size)

    # Step 1: Begin read
    print("Step 1: Client requests read for key 'user:1'")
    request = protocol.begin_read("user:1", commit_index)
    print(f"  Read index recorded: {request.read_index}")
    print(f"  Need {request.required_acks} heartbeat acks for leadership confirmation")

    # Step 2: Confirm leadership
    print("\nStep 2: Leader sends heartbeats and collects acks")
    for i in range(request.required_acks):
        confirmed = protocol.receive_heartbeat_ack(request.request_id)
        print(f"  Heartbeat ack {i+1}: leadership_confirmed={confirmed}")

    # Step 3: Wait for state machine
    print(f"\nStep 3: Wait for state machine (last_applied={last_applied}, read_index={request.read_index})")

    # Simulate applying entries
    simulated_store = {"user:1": "Alice"}
    for applied in range(last_applied, commit_index + 1):
        result = protocol.try_complete_read(
            request.request_id,
            last_applied=applied,
            read_fn=lambda k: simulated_store.get(k, None),
        )
        if result is not None:
            print(f"  Applied up to {applied}: READ COMPLETE → value={result}")
            break
        else:
            print(f"  Applied up to {applied}: waiting...")

    print(f"\nProtocol state: {protocol}")


if __name__ == "__main__":
    print("=== Linearizable Read (ReadIndex Protocol) Demo ===\n")
    simulate_linearizable_read(cluster_size=5, commit_index=42, last_applied=40)

    print("\n\n--- Scenario: Leadership Lost ---\n")
    protocol = ReadIndexProtocol(cluster_size=5)
    req = protocol.begin_read("config:timeout", 100)
    print(f"Started read: {req.request_id}")
    print(f"Pending reads: {protocol.num_pending}")

    failed = protocol.fail_all_pending("leadership lost — new election started")
    print(f"Failed {failed} pending reads")
    print(f"Protocol state: {protocol}")
