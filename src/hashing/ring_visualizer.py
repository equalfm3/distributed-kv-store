"""Hash ring visualization for debugging and understanding key distribution.

Renders the consistent hash ring as a text-based circular diagram showing
virtual node positions, key placements, and load distribution statistics.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

from .consistent_hash import HASH_SPACE, ConsistentHashRing, hash_key


@dataclass
class RingSegment:
    """A segment of the hash ring owned by a physical node.

    Attributes:
        node_id: The physical node owning this segment.
        start: Start position on the ring.
        end: End position on the ring.
        key_count: Number of keys in this segment.
    """
    node_id: str
    start: int
    end: int
    key_count: int = 0

    @property
    def size(self) -> int:
        """Size of this segment in hash space units."""
        if self.end >= self.start:
            return self.end - self.start
        return (HASH_SPACE - self.start) + self.end

    @property
    def fraction(self) -> float:
        """Fraction of the total hash space this segment covers."""
        return self.size / HASH_SPACE


def compute_segments(ring: ConsistentHashRing) -> list[RingSegment]:
    """Compute the ring segments owned by each virtual node.

    Each segment spans from one virtual node's position to the next,
    with keys in that range assigned to the segment's physical node.

    Args:
        ring: The consistent hash ring.

    Returns:
        List of ring segments in clockwise order.
    """
    if not ring.ring:
        return []

    segments: list[RingSegment] = []
    vnodes = ring.ring

    for i in range(len(vnodes)):
        current = vnodes[i]
        next_vnode = vnodes[(i + 1) % len(vnodes)]

        if i == len(vnodes) - 1:
            # Last segment wraps around
            end = vnodes[0].position
        else:
            end = next_vnode.position

        segments.append(RingSegment(
            node_id=current.physical_node,
            start=current.position,
            end=end,
        ))

    return segments


def compute_load_stats(ring: ConsistentHashRing, keys: list[str]) -> dict[str, dict[str, float]]:
    """Compute load distribution statistics per physical node.

    Args:
        ring: The consistent hash ring.
        keys: List of keys to analyze.

    Returns:
        Dictionary mapping node IDs to stats (count, percentage, deviation).
    """
    dist = ring.get_key_distribution(keys)
    total = len(keys)
    num_nodes = ring.num_physical_nodes
    ideal = total / num_nodes if num_nodes > 0 else 0

    stats: dict[str, dict[str, float]] = {}
    for node_id in sorted(ring.node_vnodes.keys()):
        count = dist.get(node_id, 0)
        pct = (count / total * 100) if total > 0 else 0
        deviation = (abs(count - ideal) / ideal * 100) if ideal > 0 else 0
        stats[node_id] = {
            "count": count,
            "percentage": pct,
            "deviation": deviation,
        }

    return stats


def render_text_ring(
    ring: ConsistentHashRing,
    keys: Optional[list[str]] = None,
    radius: int = 12,
    show_keys: int = 5,
) -> str:
    """Render a text-based visualization of the hash ring.

    Shows virtual node positions around a circle with optional key
    placements and load statistics.

    Args:
        ring: The consistent hash ring.
        keys: Optional list of keys to show on the ring.
        radius: Radius of the text circle.
        show_keys: Maximum number of keys to display.

    Returns:
        Multi-line string with the ring visualization.
    """
    lines: list[str] = []
    lines.append("╔══════════════════════════════════════╗")
    lines.append("║     Consistent Hash Ring             ║")
    lines.append("╠══════════════════════════════════════╣")

    # Node summary
    for node_id in sorted(ring.node_vnodes.keys()):
        vnodes = ring.node_vnodes[node_id]
        lines.append(f"║  {node_id}: {len(vnodes)} vnodes")

    lines.append("╠══════════════════════════════════════╣")

    # Simple circular representation using angles
    num_positions = 16
    circle_chars: list[str] = [" · "] * num_positions

    # Map vnodes to circle positions
    node_symbols: dict[str, str] = {}
    symbol_pool = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    for i, node_id in enumerate(sorted(ring.node_vnodes.keys())):
        node_symbols[node_id] = symbol_pool[i % len(symbol_pool)]

    for vnode in ring.ring[:num_positions * 2]:
        pos_idx = int(vnode.position / HASH_SPACE * num_positions) % num_positions
        sym = node_symbols.get(vnode.physical_node, "?")
        circle_chars[pos_idx] = f"[{sym}]"

    # Render as a simple ring
    top = "".join(circle_chars[:4])
    right = "  ".join(circle_chars[4:8])
    bottom = "".join(circle_chars[8:12])
    left = "  ".join(circle_chars[12:16])

    lines.append(f"║  Top:    {top}")
    lines.append(f"║  Right:  {right}")
    lines.append(f"║  Bottom: {bottom}")
    lines.append(f"║  Left:   {left}")

    # Key placement
    if keys:
        lines.append("╠══════════════════════════════════════╣")
        lines.append("║  Key Placements:")
        for key in keys[:show_keys]:
            node = ring.get_node(key)
            h = hash_key(key)
            lines.append(f"║    {key!r} → hash={h:#010x} → {node}")
        if len(keys) > show_keys:
            lines.append(f"║    ... and {len(keys) - show_keys} more keys")

    lines.append("╚══════════════════════════════════════╝")
    return "\n".join(lines)


def render_load_report(ring: ConsistentHashRing, keys: list[str]) -> str:
    """Render a load distribution report with bar chart.

    Args:
        ring: The consistent hash ring.
        keys: List of keys to analyze.

    Returns:
        Formatted report string.
    """
    stats = compute_load_stats(ring, keys)
    total = len(keys)
    num_nodes = ring.num_physical_nodes
    ideal = total / num_nodes if num_nodes > 0 else 0

    lines: list[str] = []
    lines.append(f"Load Distribution ({total} keys, {num_nodes} nodes)")
    lines.append(f"Ideal: {ideal:.0f} keys/node ({100/num_nodes:.1f}%)")
    lines.append("-" * 55)

    max_count = max((s["count"] for s in stats.values()), default=1)
    bar_width = 30

    for node_id, s in sorted(stats.items()):
        count = int(s["count"])
        pct = s["percentage"]
        dev = s["deviation"]
        bar_len = int(count / max_count * bar_width) if max_count > 0 else 0
        bar = "█" * bar_len + "░" * (bar_width - bar_len)
        lines.append(f"  {node_id:>8} |{bar}| {count:>5} ({pct:>5.1f}%, dev: {dev:>4.1f}%)")

    # Standard deviation
    counts = [int(s["count"]) for s in stats.values()]
    if counts:
        mean = sum(counts) / len(counts)
        variance = sum((c - mean) ** 2 for c in counts) / len(counts)
        std_dev = math.sqrt(variance)
        cv = (std_dev / mean * 100) if mean > 0 else 0
        lines.append("-" * 55)
        lines.append(f"  Std deviation: {std_dev:.1f} keys, CV: {cv:.1f}%")

    return "\n".join(lines)


if __name__ == "__main__":
    print("=== Hash Ring Visualizer Demo ===\n")

    ring = ConsistentHashRing(num_vnodes=50)
    for i in range(4):
        ring.add_node(f"node-{i}")

    # Generate keys
    keys = [f"user:{i}" for i in range(5000)]

    # Text ring visualization
    sample_keys = [f"user:{i}" for i in range(8)]
    print(render_text_ring(ring, keys=sample_keys))

    # Load report
    print()
    print(render_load_report(ring, keys))

    # Show effect of adding a node
    print(f"\n--- After adding node-4 ---\n")
    ring.add_node("node-4")
    print(render_load_report(ring, keys))
