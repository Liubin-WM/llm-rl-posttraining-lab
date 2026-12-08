import pytest

from diagnostics import seed_collision_audit as seeds
from diagnostics.bf16_underflow_lab import experiment


def test_bf16_updates_are_absorbed_above_half_ulp():
    result = experiment(4)
    assert result.direct_changed[0] == pytest.approx(0.01)
    assert result.master_changed == [1.0] * 4
    assert result.master_rms[-1] > result.direct_rms[-1]
    assert result.master_bf16_view_changed[0] < result.master_changed[0]


@pytest.mark.parametrize("count", [4, 8, 16, 256])
def test_aligned_schedule_is_disjoint_and_order_independent(count):
    ids = [str(i) for i in range(125)]
    allocated = seeds.schedule(ids, count)
    assert allocated == seeds.schedule(reversed(ids), count)
    assert seeds.overlap_count(allocated.values()) == 0
    assert seeds.overlap_count(seeds.adjacent_seed_demo(len(ids), count)) > 0
    assert all(r.start % 256 == 0 and 0 <= r.start < r.stop <= 2**63 for r in allocated.values())


def test_hash_ties_and_wraparound_are_resolved(monkeypatch):
    monkeypatch.setattr(seeds, "_block_index", lambda key, namespace: seeds.BLOCK_COUNT - 1)
    result = seeds.schedule(["c", "b", "a"], 256)
    assert result["a"].stop == 2**63
    assert result["b"].start == 0
    assert result["c"].start == 256
    assert seeds.overlap_count(result.values()) == 0


@pytest.mark.parametrize("keys,count", [(["a", "a"], 2), ([""], 2), (["a"], 257)])
def test_invalid_seed_batches(keys, count):
    with pytest.raises(ValueError):
        seeds.schedule(keys, count)
