"""Raft node with leader election and log replication.

Implements a complete Raft consensus node with simulated network communication.
Supports leader election with randomized timeouts, log replication with
consistency checks, and commit tracking with majority quorum.
"""

from __future__ import annotations

import argparse
import random
from dataclasses import dataclass, field
from typing import Any, Optional

from .log import RaftLog
from .rpc import (
    AppendEntriesRequest, AppendEntriesResponse, LogEntry, RPCMessage,
    RPCType, RequestVoteRequest, RequestVoteResponse,
    create_append_entries, create_vote_request,
)
from .state import NodeState, Role


@dataclass
class RaftNode:
    """A single Raft consensus node with election, replication, and commit."""

    node_id: str
    peers: list[str]
    state: NodeState = field(init=False)
    log: RaftLog = field(default_factory=RaftLog)
    outbox: list[RPCMessage] = field(default_factory=list)
    applied_commands: list[LogEntry] = field(default_factory=list)
    verbose: bool = False

    def __post_init__(self) -> None:
        self.state = NodeState(node_id=self.node_id)

    @property
    def cluster_size(self) -> int:
        """Total number of nodes in the cluster."""
        return len(self.peers) + 1

    def _log_msg(self, msg: str) -> None:
        if self.verbose:
            print(f"  [{self.node_id} t={self.state.current_term} {self.state.role.value}] {msg}")

    def tick(self, ms: int) -> None:
        """Advance simulated clock. Leaders send heartbeats; others check timeout."""
        if self.state.role == Role.LEADER:
            self._send_heartbeats()
        elif self.state.tick(ms):
            self._start_election()

    def _start_election(self) -> None:
        """Start a new election by becoming a candidate."""
        self.state.become_candidate()
        self._log_msg(f"Election for term {self.state.current_term}")
        for peer in self.peers:
            self.outbox.append(create_vote_request(
                self.state.current_term, self.node_id,
                self.log.last_index, self.log.last_term, peer))

    def _send_heartbeats(self) -> None:
        for peer in self.peers:
            self._send_append_entries(peer)

    def _send_append_entries(self, peer: str) -> None:
        """Send AppendEntries RPC to a peer with entries from next_index."""
        next_idx = self.state.leader_state.next_index.get(peer, 1)
        prev_idx = next_idx - 1
        self.outbox.append(create_append_entries(
            self.state.current_term, self.node_id, peer,
            prev_idx, self.log.get_term(prev_idx),
            self.log.get_entries_from(next_idx), self.log.commit_index))

    def handle_message(self, msg: RPCMessage) -> Optional[RPCMessage]:
        """Process an incoming RPC message and return optional response."""
        handlers = {
            RPCType.REQUEST_VOTE: self._handle_request_vote,
            RPCType.APPEND_ENTRIES: self._handle_append_entries,
        }
        if msg.rpc_type in handlers:
            return handlers[msg.rpc_type](msg)
        if msg.rpc_type == RPCType.REQUEST_VOTE_RESPONSE:
            self._handle_vote_response(msg)
        elif msg.rpc_type == RPCType.APPEND_ENTRIES_RESPONSE:
            self._handle_append_response(msg)
        return None

    def _handle_request_vote(self, msg: RPCMessage) -> RPCMessage:
        """Handle RequestVote — grant if candidate's log is up-to-date."""
        req: RequestVoteRequest = msg.payload  # type: ignore[assignment]
        self.state.update_term(req.term)
        vote_granted = False
        if req.term >= self.state.current_term:
            log_ok = (req.last_log_term > self.log.last_term or
                      (req.last_log_term == self.log.last_term and req.last_log_index >= self.log.last_index))
            if log_ok:
                vote_granted = self.state.grant_vote(req.candidate_id)
        self._log_msg(f"Vote from {req.candidate_id}: {vote_granted}")
        return RPCMessage(RPCType.REQUEST_VOTE_RESPONSE, self.node_id, msg.sender,
                          RequestVoteResponse(self.state.current_term, vote_granted, self.node_id))

    def _handle_vote_response(self, msg: RPCMessage) -> None:
        """Handle vote response — become leader if majority achieved."""
        resp: RequestVoteResponse = msg.payload  # type: ignore[assignment]
        if self.state.update_term(resp.term) or self.state.role != Role.CANDIDATE:
            return
        if resp.vote_granted:
            self.state.record_vote(resp.voter_id)
            if self.state.has_majority(self.cluster_size):
                self._log_msg("Won election — becoming leader")
                self.state.become_leader(self.peers, self.log.last_index)
                self._send_heartbeats()

    def _handle_append_entries(self, msg: RPCMessage) -> RPCMessage:
        """Handle AppendEntries — consistency check, append, advance commit."""
        req: AppendEntriesRequest = msg.payload  # type: ignore[assignment]
        if req.term >= self.state.current_term:
            self.state.become_follower(req.term, req.leader_id)
        if req.term < self.state.current_term:
            return self._ae_response(False, 0)
        self.state.reset_election_timeout()
        if not self.log.check_consistency(req.prev_log_index, req.prev_log_term):
            ct, ci = self.log.find_conflict(req.prev_log_index)
            resp = self._ae_response(False, 0)
            p: AppendEntriesResponse = resp.payload  # type: ignore[assignment]
            p.conflict_term, p.conflict_index = ct, ci
            return resp
        if req.entries:
            self.log.append_entries_from_leader(req.prev_log_index, req.entries)
        for entry in self.log.advance_commit(req.leader_commit):
            self._apply_entry(entry)
        return self._ae_response(True, self.log.last_index)

    def _handle_append_response(self, msg: RPCMessage) -> None:
        """Handle AppendEntries response — update indices or backtrack."""
        resp: AppendEntriesResponse = msg.payload  # type: ignore[assignment]
        if self.state.update_term(resp.term) or self.state.role != Role.LEADER:
            return
        follower = resp.follower_id
        if resp.success:
            self.state.leader_state.match_index[follower] = resp.match_index
            self.state.leader_state.next_index[follower] = resp.match_index + 1
            self._try_advance_commit()
        elif resp.conflict_term > 0:
            self.state.leader_state.next_index[follower] = resp.conflict_index
        else:
            cur = self.state.leader_state.next_index.get(follower, 1)
            self.state.leader_state.next_index[follower] = max(1, cur - 1)

    def _try_advance_commit(self) -> None:
        """Advance commit index if majority has replicated current-term entries."""
        for n in range(self.log.last_index, self.log.commit_index, -1):
            if self.log.get_term(n) != self.state.current_term:
                continue
            replicated = 1 + sum(1 for p in self.peers
                                 if self.state.leader_state.match_index.get(p, 0) >= n)
            if replicated > self.cluster_size // 2:
                for entry in self.log.advance_commit(n):
                    self._apply_entry(entry)
                break

    def _apply_entry(self, entry: LogEntry) -> None:
        self.applied_commands.append(entry)
        self._log_msg(f"Applied: {entry}")

    def client_request(self, command: str, key: str, value: Any = None) -> Optional[LogEntry]:
        """Handle a client request (leader only). Appends to log and replicates."""
        if self.state.role != Role.LEADER:
            return None
        entry = self.log.append(self.state.current_term, command, key, value)
        self._log_msg(f"Client: {entry}")
        self._send_heartbeats()
        return entry

    def _ae_response(self, success: bool, match_index: int) -> RPCMessage:
        return RPCMessage(RPCType.APPEND_ENTRIES_RESPONSE, self.node_id, "",
                          AppendEntriesResponse(self.state.current_term, success, self.node_id, match_index))


def _deliver(nodes: dict[str, RaftNode], alive: set[str]) -> None:
    """Deliver all pending messages between alive nodes."""
    for nid in list(alive):
        while nodes[nid].outbox:
            msg = nodes[nid].outbox.pop(0)
            if msg.receiver in alive:
                resp = nodes[msg.receiver].handle_message(msg)
                if resp and resp.sender in alive:
                    resp.receiver = msg.sender
                    nodes[msg.sender].handle_message(resp)


def simulate_cluster(cluster_size: int, verbose: bool = True, kill_node: int = -1, kill_after: int = -1) -> None:
    """Simulate a Raft cluster with leader election and log replication."""
    ids = [f"node-{i}" for i in range(cluster_size)]
    nodes = {n: RaftNode(n, [p for p in ids if p != n], verbose=verbose) for n in ids}
    alive, found = set(ids), False
    print(f"=== Raft Cluster Simulation ({cluster_size} nodes) ===\n")
    for tick in range(200):
        if kill_node >= 0 and tick == kill_after and f"node-{kill_node}" in alive:
            alive.discard(f"node-{kill_node}")
            print(f"\n*** node-{kill_node} KILLED at tick {tick} ***\n")
        for nid in list(alive):
            nodes[nid].tick(ms=random.randint(10, 30))
        _deliver(nodes, alive)
        leaders = [n for n in alive if nodes[n].state.role == Role.LEADER]
        if leaders and not found:
            found, ldr = True, leaders[0]
            print(f"Leader: {ldr} (term {nodes[ldr].state.current_term})\n")
            for i in range(5):
                nodes[ldr].client_request("PUT", f"key-{i}", f"value-{i}")
            for _ in range(20):
                for nid in list(alive):
                    nodes[nid].tick(ms=15)
                _deliver(nodes, alive)
            print("--- Cluster State ---")
            for nid in sorted(alive):
                n = nodes[nid]
                print(f"  {nid}: {n.state.role.value}, log={n.log.last_index}, "
                      f"committed={n.log.commit_index}, applied={len(n.applied_commands)}")
            break
    if not found:
        print("No leader elected within simulation time.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Raft cluster simulation")
    parser.add_argument("--cluster-size", type=int, default=3)
    parser.add_argument("--verbose", action="store_true", default=True)
    parser.add_argument("--kill-node", type=int, default=-1)
    parser.add_argument("--after", type=int, default=10)
    args = parser.parse_args()
    simulate_cluster(args.cluster_size, args.verbose, args.kill_node, args.after)
