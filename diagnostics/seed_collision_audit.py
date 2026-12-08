"""Allocate disjoint, 256-aligned seed blocks for a finite batch of prompts."""
from collections import Counter
from collections.abc import Iterable
import hashlib


BLOCK = 256
BLOCK_COUNT = 1 << 55


def _validate_count(samples: int) -> None:
    if not 1 <= samples <= BLOCK:
        raise ValueError("The number of samples must be between 1 and 256")


def overlap_count(schedules: Iterable[Iterable[int]]) -> int:
    """Count excess occurrences, so a seed used three times counts as two overlaps."""
    return sum(n - 1 for n in Counter(seed for row in schedules for seed in row).values())


def adjacent_seed_demo(prompt_count: int, samples: int) -> list[range]:
    _validate_count(samples)
    if prompt_count < 1:
        raise ValueError("Prompt count must be positive")
    return [range(parent, parent + samples) for parent in range(prompt_count)]


def _block_index(prompt_id: str, namespace: str) -> int:
    key = namespace.encode("utf-8")
    identity = prompt_id.encode("utf-8")
    digest = hashlib.sha256(len(key).to_bytes(8, "big") + key + identity).digest()
    return int.from_bytes(digest[:8], "big") >> 9


def schedule(prompt_ids: Iterable[str], samples: int, *, namespace: str = "demo") -> dict[str, range]:
    """Resolve hash collisions by deterministic probing within this allocation."""
    _validate_count(samples)
    ids = list(prompt_ids)
    if any(not isinstance(key, str) or not key for key in ids) or len(ids) != len(set(ids)):
        raise ValueError("Prompt IDs must be unique nonempty strings")
    if len(ids) > BLOCK_COUNT:
        raise ValueError("Requested more seed blocks than the 63-bit space allows")
    used: set[int] = set()
    result = {}
    for key in sorted(ids):
        block = _block_index(key, namespace)
        while block in used:
            block = (block + 1) % BLOCK_COUNT
        used.add(block)
        start = block * BLOCK
        result[key] = range(start, start + samples)
    return result


def main() -> None:
    ids = [f"prompt-{i:03d}" for i in range(128)]
    for samples in (4, 8, 16):
        adjacent = overlap_count(adjacent_seed_demo(len(ids), samples))
        allocated = overlap_count(schedule(ids, samples).values())
        print(f"K={samples}: adjacent repeats={adjacent}, disjoint allocation repeats={allocated}")


if __name__ == "__main__":
    main()
