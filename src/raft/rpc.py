"""RequestVote and AppendEntries RPC definitions for Raft consensus.

Defines the message types exchanged between Raft nodes during leader election
and log replication. All RPCs include term numbers for consistency checking.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class RPCType(Enum):
    """Types of Raft RPC messages."""
    REQUEST_VOTE = "request_vote"
    REQUEST_VOTE_RESPONSE = "request_vote_response"
    APPEND_ENTRIES = "append_entries"
    APPEND_ENTRIES_RESPONSE = "append_entries_response"


@dataclass
class LogEntry:
    """A single entry in the Raft replicated log.

    Attributes:
        term: The term when the entry was created.
        index: Position in the log (1-indexed).
        command: The state machine command (e.g., PUT/GET/DELETE).
        key: The key for the KV operation.
        value: The value for PUT operations (None for GET/DELETE).
    """
    term: int
    index: int
    command: str
    key: str = ""
    value: Any = None

    def __repr__(self) -> str:
        return f"LogEntry(term={self.term}, idx={self.index}, cmd={self.command}, key={self.key!r})"


@dataclass
class RequestVoteRequest:
    """Sent by candidates to gather votes during an election.

    Attributes:
        term: Candidate's current term.
        candidate_id: ID of the candidate requesting the vote.
        last_log_index: Index of candidate's last log entry.
        last_log_term: Term of candidate's last log entry.
    """
    term: int
    candidate_id: str
    last_log_index: int = 0
    last_log_term: int = 0


@dataclass
class RequestVoteResponse:
    """Response to a RequestVote RPC.

    Attributes:
        term: Current term of the responding node (for candidate to update itself).
        vote_granted: True if the vote was granted.
        voter_id: ID of the responding node.
    """
    term: int
    vote_granted: bool
    voter_id: str = ""


@dataclass
class AppendEntriesRequest:
    """Sent by the leader to replicate log entries and serve as heartbeats.

    An empty entries list serves as a heartbeat. The prev_log_index and
    prev_log_term fields enable the consistency check — the follower rejects
    the RPC if its log doesn't match at that position.

    Attributes:
        term: Leader's current term.
        leader_id: ID of the leader sending the RPC.
        prev_log_index: Index of log entry immediately preceding new ones.
        prev_log_term: Term of the entry at prev_log_index.
        entries: Log entries to replicate (empty for heartbeat).
        leader_commit: Leader's commit index.
    """
    term: int
    leader_id: str
    prev_log_index: int = 0
    prev_log_term: int = 0
    entries: list[LogEntry] = field(default_factory=list)
    leader_commit: int = 0


@dataclass
class AppendEntriesResponse:
    """Response to an AppendEntries RPC.

    Includes conflict_term and conflict_index for optimized log backtracking.
    When a follower rejects an AppendEntries, it reports the conflicting term
    so the leader can skip entire terms instead of decrementing one at a time.

    Attributes:
        term: Current term of the responding node.
        success: True if the follower's log matched and entries were appended.
        follower_id: ID of the responding node.
        match_index: The highest log index known to be replicated on this follower.
        conflict_term: Term of the conflicting entry (0 if no conflict).
        conflict_index: First index of the conflicting term (0 if no conflict).
    """
    term: int
    success: bool
    follower_id: str = ""
    match_index: int = 0
    conflict_term: int = 0
    conflict_index: int = 0


@dataclass
class RPCMessage:
    """Wrapper for all RPC messages with routing information.

    Attributes:
        rpc_type: The type of RPC message.
        sender: ID of the sending node.
        receiver: ID of the intended recipient.
        payload: The actual RPC request or response.
    """
    rpc_type: RPCType
    sender: str
    receiver: str
    payload: RequestVoteRequest | RequestVoteResponse | AppendEntriesRequest | AppendEntriesResponse


def create_vote_request(
    term: int, candidate_id: str, last_log_index: int, last_log_term: int, target: str
) -> RPCMessage:
    """Create a RequestVote RPC message.

    Args:
        term: Candidate's current term.
        candidate_id: ID of the candidate.
        last_log_index: Index of candidate's last log entry.
        last_log_term: Term of candidate's last log entry.
        target: ID of the node to send the vote request to.

    Returns:
        An RPCMessage wrapping the RequestVoteRequest.
    """
    return RPCMessage(
        rpc_type=RPCType.REQUEST_VOTE,
        sender=candidate_id,
        receiver=target,
        payload=RequestVoteRequest(
            term=term,
            candidate_id=candidate_id,
            last_log_index=last_log_index,
            last_log_term=last_log_term,
        ),
    )


def create_append_entries(
    term: int,
    leader_id: str,
    target: str,
    prev_log_index: int = 0,
    prev_log_term: int = 0,
    entries: list[LogEntry] | None = None,
    leader_commit: int = 0,
) -> RPCMessage:
    """Create an AppendEntries RPC message.

    Args:
        term: Leader's current term.
        leader_id: ID of the leader.
        target: ID of the follower to send entries to.
        prev_log_index: Index of entry preceding new ones.
        prev_log_term: Term of entry at prev_log_index.
        entries: Log entries to replicate.
        leader_commit: Leader's commit index.

    Returns:
        An RPCMessage wrapping the AppendEntriesRequest.
    """
    return RPCMessage(
        rpc_type=RPCType.APPEND_ENTRIES,
        sender=leader_id,
        receiver=target,
        payload=AppendEntriesRequest(
            term=term,
            leader_id=leader_id,
            prev_log_index=prev_log_index,
            prev_log_term=prev_log_term,
            entries=entries or [],
            leader_commit=leader_commit,
        ),
    )


if __name__ == "__main__":
    # Demo: create and inspect RPC messages
    print("=== Raft RPC Message Types ===\n")

    vote_req = create_vote_request(term=2, candidate_id="node-1", last_log_index=5, last_log_term=1, target="node-2")
    print(f"RequestVote: {vote_req.payload}")

    vote_resp = RequestVoteResponse(term=2, vote_granted=True, voter_id="node-2")
    print(f"VoteResponse: {vote_resp}")

    entry = LogEntry(term=2, index=6, command="PUT", key="user:1", value="Alice")
    ae_req = create_append_entries(
        term=2, leader_id="node-1", target="node-2",
        prev_log_index=5, prev_log_term=1, entries=[entry], leader_commit=5,
    )
    print(f"\nAppendEntries: {ae_req.payload}")

    ae_resp = AppendEntriesResponse(term=2, success=True, follower_id="node-2", match_index=6)
    print(f"AppendResponse: {ae_resp}")

    print("\n=== RPC Types ===")
    for rpc_type in RPCType:
        print(f"  {rpc_type.value}")
