"""Write-ahead log (WAL) for crash recovery.

All state machine mutations are written to the WAL before being applied,
ensuring durability. On recovery, the WAL is replayed to reconstruct
the state machine to its last consistent state.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field
from typing import Any, Optional


@dataclass
class WALEntry:
    """A single entry in the write-ahead log.

    Attributes:
        sequence: Monotonically increasing sequence number.
        term: Raft term when this entry was written.
        command: The state machine command (PUT, DELETE).
        key: The key for the operation.
        value: The value for PUT operations.
        timestamp: Time when the entry was written.
        committed: Whether this entry has been committed.
    """
    sequence: int
    term: int
    command: str
    key: str
    value: Any = None
    timestamp: float = 0.0
    committed: bool = False

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a dictionary for JSON storage."""
        return {
            "seq": self.sequence,
            "term": self.term,
            "cmd": self.command,
            "key": self.key,
            "val": self.value,
            "ts": self.timestamp,
            "committed": self.committed,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> WALEntry:
        """Deserialize from a dictionary.

        Args:
            data: Dictionary with WAL entry fields.

        Returns:
            A WALEntry instance.
        """
        return cls(
            sequence=data["seq"],
            term=data["term"],
            command=data["cmd"],
            key=data["key"],
            value=data.get("val"),
            timestamp=data.get("ts", 0.0),
            committed=data.get("committed", False),
        )


@dataclass
class WriteAheadLog:
    """Write-ahead log for crash recovery.

    Entries are appended sequentially and can be marked as committed.
    On recovery, only committed entries are replayed to the state machine.
    Supports in-memory operation (for simulation) or file-backed persistence.

    Attributes:
        entries: The WAL entries in order.
        next_sequence: Next sequence number to assign.
        file_path: Optional path for persistent storage.
        sync_on_write: Whether to fsync after each write.
    """
    entries: list[WALEntry] = field(default_factory=list)
    next_sequence: int = 1
    file_path: Optional[str] = None
    sync_on_write: bool = False

    def append(self, term: int, command: str, key: str, value: Any = None) -> WALEntry:
        """Append a new entry to the WAL.

        Args:
            term: The Raft term.
            command: The state machine command.
            key: The key for the operation.
            value: The value for PUT operations.

        Returns:
            The newly created WAL entry.
        """
        entry = WALEntry(
            sequence=self.next_sequence,
            term=term,
            command=command,
            key=key,
            value=value,
            timestamp=time.monotonic(),
        )
        self.entries.append(entry)
        self.next_sequence += 1

        if self.file_path:
            self._persist_entry(entry)

        return entry

    def mark_committed(self, up_to_sequence: int) -> int:
        """Mark entries as committed up to the given sequence number.

        Args:
            up_to_sequence: Commit all entries with sequence <= this value.

        Returns:
            Number of entries newly committed.
        """
        count = 0
        for entry in self.entries:
            if entry.sequence <= up_to_sequence and not entry.committed:
                entry.committed = True
                count += 1
        return count

    def get_committed_entries(self) -> list[WALEntry]:
        """Get all committed entries for replay.

        Returns:
            List of committed WAL entries in order.
        """
        return [e for e in self.entries if e.committed]

    def get_uncommitted_entries(self) -> list[WALEntry]:
        """Get all uncommitted entries (pending replication).

        Returns:
            List of uncommitted WAL entries.
        """
        return [e for e in self.entries if not e.committed]

    def truncate_committed(self, up_to_sequence: int) -> int:
        """Remove committed entries up to the given sequence (after snapshot).

        Args:
            up_to_sequence: Remove committed entries with sequence <= this value.

        Returns:
            Number of entries removed.
        """
        before = len(self.entries)
        self.entries = [
            e for e in self.entries
            if not (e.committed and e.sequence <= up_to_sequence)
        ]
        return before - len(self.entries)

    def replay(self) -> list[WALEntry]:
        """Get committed entries for replay during recovery.

        Returns:
            List of committed entries in sequence order.
        """
        committed = self.get_committed_entries()
        committed.sort(key=lambda e: e.sequence)
        return committed

    def _persist_entry(self, entry: WALEntry) -> None:
        """Write an entry to the WAL file.

        Args:
            entry: The entry to persist.
        """
        if not self.file_path:
            return

        os.makedirs(os.path.dirname(self.file_path) or ".", exist_ok=True)
        with open(self.file_path, "a") as f:
            f.write(json.dumps(entry.to_dict()) + "\n")
            if self.sync_on_write:
                f.flush()
                os.fsync(f.fileno())

    def load_from_file(self) -> int:
        """Load WAL entries from the file.

        Returns:
            Number of entries loaded.
        """
        if not self.file_path or not os.path.exists(self.file_path):
            return 0

        count = 0
        with open(self.file_path, "r") as f:
            for line in f:
                line = line.strip()
                if line:
                    data = json.loads(line)
                    entry = WALEntry.from_dict(data)
                    self.entries.append(entry)
                    self.next_sequence = max(self.next_sequence, entry.sequence + 1)
                    count += 1
        return count

    @property
    def size(self) -> int:
        """Number of entries in the WAL."""
        return len(self.entries)

    @property
    def committed_count(self) -> int:
        """Number of committed entries."""
        return sum(1 for e in self.entries if e.committed)

    def __repr__(self) -> str:
        return (
            f"WAL(entries={self.size}, committed={self.committed_count}, "
            f"next_seq={self.next_sequence})"
        )


if __name__ == "__main__":
    print("=== Write-Ahead Log Demo ===\n")

    wal = WriteAheadLog()

    # Append entries
    for i in range(10):
        entry = wal.append(term=1, command="PUT", key=f"key-{i}", value=f"val-{i}")
        print(f"Appended: seq={entry.sequence}, {entry.command} {entry.key}={entry.value}")

    print(f"\nWAL state: {wal}")

    # Commit some entries
    committed = wal.mark_committed(up_to_sequence=7)
    print(f"\nCommitted {committed} entries (up to seq 7)")
    print(f"WAL state: {wal}")

    # Replay committed entries
    print("\nReplay (committed entries):")
    for entry in wal.replay():
        print(f"  seq={entry.sequence}: {entry.command} {entry.key}={entry.value}")

    # Show uncommitted
    uncommitted = wal.get_uncommitted_entries()
    print(f"\nUncommitted entries: {len(uncommitted)}")
    for entry in uncommitted:
        print(f"  seq={entry.sequence}: {entry.command} {entry.key}={entry.value}")

    # Truncate after snapshot
    removed = wal.truncate_committed(up_to_sequence=5)
    print(f"\nTruncated {removed} committed entries (up to seq 5)")
    print(f"WAL state: {wal}")

    # Remaining entries
    print("\nRemaining entries:")
    for entry in wal.entries:
        status = "committed" if entry.committed else "pending"
        print(f"  seq={entry.sequence}: {entry.command} {entry.key} [{status}]")
