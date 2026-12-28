"""Category-fair frontier with an atomic JSON checkpoint.

Each category has its own queue, ordered by depth then discovery order. ``pop`` takes a
``rank`` function chosen by the crawler, applied to the head of each non-empty queue; the
lowest-ranked head is returned. The crawler ranks seeds first, then the category that is
furthest below its weighted share of the fetches made so far, so one large
section can no longer starve the others (pilot r1 defect) and departments cannot exhaust
the budget (legacy S2).
"""

from __future__ import annotations

import heapq
import json
import os
import tempfile
from collections.abc import Callable, Iterator
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


@dataclass(frozen=True, order=True)
class FrontierItem:
    priority: int
    depth: int
    seq: int
    url: str = field(compare=False)  # canonical
    discovered_url: str = field(compare=False)
    discovered_from: str | None = field(compare=False)
    category: str = field(compare=False)

    @property
    def is_seed(self) -> bool:
        return self.depth == 0 and self.discovered_from is None


@dataclass
class Frontier:
    queues: dict[str, list[FrontierItem]] = field(default_factory=dict)  # heaps per category
    seen: set[str] = field(
        default_factory=set
    )  # canonical URLs (or raw:<url>) ever recorded/queued
    next_seq: int = 0

    def push(
        self,
        priority: int,
        depth: int,
        url: str,
        discovered_url: str,
        discovered_from: str | None,
        category: str,
    ) -> None:
        item = FrontierItem(
            priority, depth, self.next_seq, url, discovered_url, discovered_from, category
        )
        self.next_seq += 1
        self.requeue(item)

    def requeue(self, item: FrontierItem) -> None:
        """Put an item back unchanged (same sequence number), e.g. after a server backoff."""
        heapq.heappush(self.queues.setdefault(item.category, []), item)

    def pop(self, rank: Callable[[FrontierItem], Any] | None = None) -> FrontierItem:
        """Pop the head of the queue whose head ranks lowest (default: the item order)."""
        heads = [queue[0] for queue in self.queues.values() if queue]
        if not heads:
            raise IndexError("pop from an empty frontier")
        best = min(heads, key=rank) if rank is not None else min(heads)
        return heapq.heappop(self.queues[best.category])

    def discard(self, urls: set[str]) -> None:
        for category, queue in self.queues.items():
            kept = [item for item in queue if item.url not in urls]
            heapq.heapify(kept)
            self.queues[category] = kept

    def items(self) -> Iterator[FrontierItem]:
        for queue in self.queues.values():
            yield from queue

    def __len__(self) -> int:
        return sum(len(queue) for queue in self.queues.values())


@dataclass(frozen=True)
class Checkpoint:
    last_record_id: int
    frontier: Frontier
    elapsed_s: float = 0.0  # cumulative crawl wall clock up to this checkpoint
    bytes_downloaded: int = 0  # cumulative downloaded bytes up to this checkpoint


def atomic_write_text(path: Path, text: str) -> None:
    """Write via a temp file in the same directory, fsync, then rename over the target."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}-")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, path)
    finally:
        Path(tmp_name).unlink(missing_ok=True)


def save_checkpoint(path: Path, checkpoint: Checkpoint) -> None:
    payload = {
        "version": 1,
        "last_record_id": checkpoint.last_record_id,
        "elapsed_s": checkpoint.elapsed_s,
        "bytes_downloaded": checkpoint.bytes_downloaded,
        "next_seq": checkpoint.frontier.next_seq,
        "frontier": [asdict(item) for item in sorted(checkpoint.frontier.items())],
        "seen": sorted(checkpoint.frontier.seen),
    }
    atomic_write_text(path, json.dumps(payload))


def load_checkpoint(path: Path) -> Checkpoint:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("version") != 1:
        raise ValueError(f"unsupported checkpoint version in {path}")
    frontier = Frontier(seen=set(payload["seen"]), next_seq=payload["next_seq"])
    for item in payload["frontier"]:
        frontier.requeue(FrontierItem(**item))
    return Checkpoint(
        last_record_id=payload["last_record_id"],
        frontier=frontier,
        elapsed_s=float(payload["elapsed_s"]),
        bytes_downloaded=int(payload["bytes_downloaded"]),
    )
