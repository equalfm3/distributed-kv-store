"""Replicated log with commit tracking for Raft consensus.

The log is the core data structure in Raft — all state machine operations
are first appended to the log, replicated to a majority, then applied.
This module handles log storage, consistency checks, and commit advancement.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from .rpc import LogEntry


@dataclass
class RaftLog:
    """Replicated log for a Raft node.

    Entries are 1-indexed (index 0 is a sentinel). The log supports
    append, truncation (for conflict resolution), and commit tracking.

    Attributes:
        entries: The log entries (index 0 is a sentinel with term 0).
        commit_index: Highest index known to be committed.
        last_applied: Highest index applied to the state machine.
    """
    entries: list[LogEntry] = field(default_factory=lambda: [LogEntry(term=0, index=0, command="SENTINEL")])
    commit_index: int = 0
    last_applied: int = 0

    @property
    def last_index(self) -> int:
        """Index of the last log entry."""
        return len(self.entries) - 1

    @property
    def last_term(self) -> int:
        """Term of the last log entry."""
        return self.entries[-1].term if self.entries else 0

    def get_entry(self, index: int) -> Optional[LogEntry]:
        """Get a log entry by index.

        Args:
            index: The 1-based log index.

        Returns:
            The log entry, or None if the index is out of range.
        """
        if 0 <= index < len(self.entries):
            return self.entries[index]
        return None

    def get_term(self, index: int) -> int:
        """Get the term of a log entry at the given index.

        Args:
            index: The log index.

        Returns:
            The term at that index, or 0 if out of range.
        """
        entry = self.get_entry(index)
        return entry.term if entry else 0

    def append(self, term: int, command: str, key: str = "", value: object = None) -> LogEntry:
        """Append a new entry to the log.

        Args:
            term: The current term.
            command: The state machine command.
            key: The key for KV operations.
            value: The value for PUT operations.

        Returns:
            The newly created log entry.
        """
        entry = LogEntry(
            term=term,
            index=self.last_index + 1,
            command=command,
            key=key,
            value=value,
        )
        self.entries.append(entry)
        return entry

    def append_entry(self, entry: LogEntry) -> None:
        """Append an existing log entry (used during replication).

        Args:
            entry: The log entry to append.
        """
        self.entries.append(entry)

    def check_consistency(self, prev_log_index: int, prev_log_term: int) -> bool:
        """Check if the log matches at the given position.

        This is the consistency check from AppendEntries — the follower
        verifies that its log contains an entry at prev_log_index with
        the matching term.

        Args:
            prev_log_index: Index of the entry preceding new ones.
            prev_log_term: Expected term at prev_log_index.

        Returns:
            True if the log matches at that position.
        """
        if prev_log_index == 0:
            return True
        if prev_log_index > self.last_index:
            return False
        return self.entries[prev_log_index].term == prev_log_term

    def find_conflict(self, prev_log_index: int) -> tuple[int, int]:
        """Find the conflicting term and its first index for optimized backtracking.

        When a follower rejects an AppendEntries, it reports the conflicting
        term so the leader can skip entire terms.

        Args:
            prev_log_index: The index where the conflict was detected.

        Returns:
            Tuple of (conflict_term, first_index_of_conflict_term).
        """
        if prev_log_index > self.last_index:
            return 0, self.last_index + 1

        conflict_term = self.entries[prev_log_index].term
        first_index = prev_log_index
        while first_index > 1 and self.entries[first_index - 1].term == conflict_term:
            first_index -= 1
        return conflict_term, first_index

    def truncate_from(self, index: int) -> int:
        """Truncate the log from the given index (inclusive).

        Used to resolve conflicts — removes entries that don't match
        the leader's log.

        Args:
            index: The index from which to truncate.

        Returns:
            Number of entries removed.
        """
        if index <= 0 or index > self.last_index:
            return 0
        removed = len(self.entries) - index
        self.entries = self.entries[:index]
        return removed

    def append_entries_from_leader(
        self, prev_log_index: int, entries: list[LogEntry]
    ) -> bool:
        """Append entries received from the leader, handling conflicts.

        If existing entries conflict with new ones (same index, different term),
        the conflicting entries and everything after them are deleted.

        Args:
            prev_log_index: Index of the entry preceding the new ones.
            entries: New entries from the leader.

        Returns:
            True if entries were successfully appended.
        """
        insert_index = prev_log_index + 1
        for i, entry in enumerate(entries):
            log_index = insert_index + i
            if log_index <= self.last_index:
                if self.entries[log_index].term != entry.term:
                    self.truncate_from(log_index)
                    self.entries.append(entry)
                # If terms match, skip (already have this entry)
            else:
                self.entries.append(entry)
        return True

    def advance_commit(self, leader_commit: int) -> list[LogEntry]:
        """Advance the commit index and return newly committed entries.

        Args:
            leader_commit: The leader's commit index.

        Returns:
            List of entries that became committed.
        """
        old_commit = self.commit_index
        self.commit_index = min(leader_commit, self.last_index)
        if self.commit_index > old_commit:
            return self.entries[old_commit + 1: self.commit_index + 1]
        return []

    def get_uncommitted_entries(self) -> list[LogEntry]:
        """Get all entries that are appended but not yet committed.

        Returns:
            List of uncommitted entries.
        """
        if self.commit_index < self.last_index:
            return self.entries[self.commit_index + 1:]
        return []

    def get_entries_from(self, start_index: int) -> list[LogEntry]:
        """Get all entries starting from the given index.

        Args:
            start_index: The starting index (inclusive).

        Returns:
            List of entries from start_index to the end.
        """
        if start_index > self.last_index:
            return []
        return list(self.entries[max(1, start_index):])

    def apply_next(self) -> Optional[LogEntry]:
        """Get the next entry to apply to the state machine.

        Returns:
            The next entry to apply, or None if caught up.
        """
        if self.last_applied < self.commit_index:
            self.last_applied += 1
            return self.entries[self.last_applied]
        return None

    def __len__(self) -> int:
        return self.last_index  # Exclude sentinel

    def __repr__(self) -> str:
        return f"RaftLog(entries={self.last_index}, committed={self.commit_index}, applied={self.last_applied})"


if __name__ == "__main__":
    print("=== Raft Replicated Log Demo ===\n")

    log = RaftLog()
    print(f"Empty log: {log}")

    # Leader appends entries
    for i in range(5):
        entry = log.append(term=1, command="PUT", key=f"key-{i}", value=f"val-{i}")
        print(f"Appended: {entry}")

    print(f"\nLog state: {log}")
    print(f"Last index: {log.last_index}, Last term: {log.last_term}")

    # Consistency check
    print(f"\nConsistency check (idx=3, term=1): {log.check_consistency(3, 1)}")
    print(f"Consistency check (idx=3, term=2): {log.check_consistency(3, 2)}")

    # Commit entries
    committed = log.advance_commit(3)
    print(f"\nCommitted {len(committed)} entries: {committed}")
    print(f"Log state: {log}")

    # Apply to state machine
    print("\nApplying committed entries:")
    while (entry := log.apply_next()) is not None:
        print(f"  Applied: {entry}")
    print(f"Log state: {log}")

    # Simulate conflict resolution
    print("\n--- Conflict Resolution ---")
    log2 = RaftLog()
    log2.append(term=1, command="PUT", key="a", value="1")
    log2.append(term=1, command="PUT", key="b", value="2")
    log2.append(term=2, command="PUT", key="c", value="3")  # Conflict here

    # Leader sends entries with different term at index 3
    leader_entries = [LogEntry(term=3, index=3, command="PUT", key="c", value="new")]
    log2.append_entries_from_leader(prev_log_index=2, entries=leader_entries)
    print(f"After conflict resolution: {[e for e in log2.entries[1:]]}")
