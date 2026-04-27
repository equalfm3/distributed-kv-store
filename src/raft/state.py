"""Raft node state: follower, candidate, leader transitions.

Implements the Raft state machine with proper term management, vote tracking,
and state transition rules. Each node starts as a follower and transitions
based on election timeouts and vote results.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional


class Role(Enum):
    """Raft node roles."""
    FOLLOWER = "follower"
    CANDIDATE = "candidate"
    LEADER = "leader"


# Election timeout range in simulated milliseconds
ELECTION_TIMEOUT_MIN = 150
ELECTION_TIMEOUT_MAX = 300
HEARTBEAT_INTERVAL = 50


@dataclass
class PersistentState:
    """State that must survive crashes (persisted to stable storage).

    Attributes:
        current_term: Latest term the node has seen.
        voted_for: Candidate ID that received vote in current term (None if none).
    """
    current_term: int = 0
    voted_for: Optional[str] = None


@dataclass
class VolatileState:
    """State that can be reconstructed after a crash.

    Attributes:
        commit_index: Highest log entry known to be committed.
        last_applied: Highest log entry applied to state machine.
    """
    commit_index: int = 0
    last_applied: int = 0


@dataclass
class LeaderState:
    """State maintained only by the leader, reinitialized after election.

    Attributes:
        next_index: For each follower, index of next log entry to send.
        match_index: For each follower, highest log entry known to be replicated.
    """
    next_index: dict[str, int] = field(default_factory=dict)
    match_index: dict[str, int] = field(default_factory=dict)

    def initialize(self, peers: list[str], last_log_index: int) -> None:
        """Initialize leader state after winning an election.

        Args:
            peers: List of peer node IDs.
            last_log_index: Index of the leader's last log entry.
        """
        for peer in peers:
            self.next_index[peer] = last_log_index + 1
            self.match_index[peer] = 0


@dataclass
class NodeState:
    """Complete state of a Raft node.

    Manages role transitions, term updates, and vote tracking. Enforces
    the Raft invariant that a node votes for at most one candidate per term.

    Attributes:
        node_id: Unique identifier for this node.
        role: Current role (follower, candidate, leader).
        persistent: State that survives crashes.
        volatile: Reconstructable state.
        leader_state: State maintained only when this node is leader.
        leader_id: ID of the current known leader (None if unknown).
        votes_received: Set of node IDs that voted for this node (candidate only).
        election_timeout: Current randomized election timeout in ms.
        elapsed_ms: Time elapsed since last heartbeat or election reset.
    """
    node_id: str
    role: Role = Role.FOLLOWER
    persistent: PersistentState = field(default_factory=PersistentState)
    volatile: VolatileState = field(default_factory=VolatileState)
    leader_state: LeaderState = field(default_factory=LeaderState)
    leader_id: Optional[str] = None
    votes_received: set[str] = field(default_factory=set)
    election_timeout: int = 0
    elapsed_ms: int = 0

    def __post_init__(self) -> None:
        self.reset_election_timeout()

    def reset_election_timeout(self) -> None:
        """Randomize the election timeout to prevent split votes."""
        self.election_timeout = random.randint(ELECTION_TIMEOUT_MIN, ELECTION_TIMEOUT_MAX)
        self.elapsed_ms = 0

    @property
    def current_term(self) -> int:
        """Current term number."""
        return self.persistent.current_term

    @property
    def voted_for(self) -> Optional[str]:
        """Candidate voted for in current term."""
        return self.persistent.voted_for

    def become_follower(self, term: int, leader_id: Optional[str] = None) -> None:
        """Transition to follower state.

        Called when discovering a higher term or when a valid leader is found.

        Args:
            term: The new term to adopt.
            leader_id: ID of the known leader (if any).
        """
        if term > self.persistent.current_term:
            self.persistent.voted_for = None
        self.persistent.current_term = term
        self.role = Role.FOLLOWER
        self.leader_id = leader_id
        self.votes_received.clear()
        self.reset_election_timeout()

    def become_candidate(self) -> None:
        """Transition to candidate state and start an election.

        Increments the term, votes for self, and resets the election timeout.
        """
        self.persistent.current_term += 1
        self.role = Role.CANDIDATE
        self.persistent.voted_for = self.node_id
        self.votes_received = {self.node_id}
        self.leader_id = None
        self.reset_election_timeout()

    def become_leader(self, peers: list[str], last_log_index: int) -> None:
        """Transition to leader state after winning an election.

        Initializes next_index and match_index for all peers.

        Args:
            peers: List of peer node IDs.
            last_log_index: Index of this node's last log entry.
        """
        self.role = Role.LEADER
        self.leader_id = self.node_id
        self.leader_state = LeaderState()
        self.leader_state.initialize(peers, last_log_index)

    def grant_vote(self, candidate_id: str) -> bool:
        """Attempt to grant a vote to a candidate.

        A vote is granted only if the node hasn't voted in this term or
        has already voted for this candidate.

        Args:
            candidate_id: ID of the candidate requesting the vote.

        Returns:
            True if the vote was granted.
        """
        if self.persistent.voted_for is None or self.persistent.voted_for == candidate_id:
            self.persistent.voted_for = candidate_id
            self.reset_election_timeout()
            return True
        return False

    def record_vote(self, voter_id: str) -> None:
        """Record a vote received from another node.

        Args:
            voter_id: ID of the node that granted its vote.
        """
        self.votes_received.add(voter_id)

    def has_majority(self, cluster_size: int) -> bool:
        """Check if this candidate has received a majority of votes.

        Args:
            cluster_size: Total number of nodes in the cluster.

        Returns:
            True if votes received exceed half the cluster size.
        """
        return len(self.votes_received) > cluster_size // 2

    def update_term(self, term: int) -> bool:
        """Update term if the received term is higher.

        If a higher term is discovered, the node reverts to follower.

        Args:
            term: Term from a received RPC.

        Returns:
            True if the term was updated (node stepped down).
        """
        if term > self.persistent.current_term:
            self.become_follower(term)
            return True
        return False

    def tick(self, ms: int) -> bool:
        """Advance the simulated clock and check for election timeout.

        Args:
            ms: Milliseconds to advance.

        Returns:
            True if the election timeout has expired (follower/candidate should start election).
        """
        if self.role == Role.LEADER:
            return False
        self.elapsed_ms += ms
        return self.elapsed_ms >= self.election_timeout

    def __repr__(self) -> str:
        return (
            f"NodeState(id={self.node_id}, role={self.role.value}, "
            f"term={self.current_term}, voted_for={self.voted_for})"
        )


if __name__ == "__main__":
    print("=== Raft State Machine Demo ===\n")

    # Create a 3-node cluster
    nodes = [NodeState(node_id=f"node-{i}") for i in range(3)]
    for n in nodes:
        print(f"Initial: {n}")

    # Node 0 times out and becomes candidate
    print("\n--- Node 0 starts election ---")
    nodes[0].become_candidate()
    print(f"After candidacy: {nodes[0]}")
    print(f"Votes: {nodes[0].votes_received}")

    # Nodes 1 and 2 grant votes
    for i in [1, 2]:
        granted = nodes[i].grant_vote("node-0")
        nodes[0].record_vote(f"node-{i}")
        print(f"Node {i} voted: {granted}")

    # Check majority
    print(f"\nHas majority (cluster=3): {nodes[0].has_majority(3)}")

    # Become leader
    peers = ["node-1", "node-2"]
    nodes[0].become_leader(peers, last_log_index=0)
    print(f"After election: {nodes[0]}")
    print(f"Leader next_index: {nodes[0].leader_state.next_index}")

    # Simulate term update
    print("\n--- Higher term discovered ---")
    stepped_down = nodes[0].update_term(5)
    print(f"Stepped down: {stepped_down}")
    print(f"After step-down: {nodes[0]}")
