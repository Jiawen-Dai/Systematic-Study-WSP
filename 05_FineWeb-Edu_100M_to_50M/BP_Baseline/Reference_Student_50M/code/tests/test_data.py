from __future__ import annotations

from pathlib import Path

import numpy as np

from data import MAX_OPEN_SHARDS_PER_WORKER, StatelessRandomBlockDataset


def _write_sequential_shard(path: Path, token_count: int) -> str:
    np.arange(token_count, dtype=np.uint16).tofile(path)
    return str(path)


def _dataset(
    path: str,
    *,
    sequence_length: int,
    samples: int,
    rank: int = 0,
    world_size: int = 1,
) -> StatelessRandomBlockDataset:
    return StatelessRandomBlockDataset(
        [path],
        sequence_length=sequence_length,
        dtype="uint16",
        samples=samples,
        seed=137,
        rank=rank,
        world_size=world_size,
    )


def test_single_epoch_visits_every_block_once(tmp_path: Path) -> None:
    # N=5 and stride=4 over 37 tokens produce starts 0, 4, ..., 32.
    path = _write_sequential_shard(tmp_path / "train.bin", token_count=37)
    dataset = _dataset(path, sequence_length=5, samples=9)

    starts = [int(dataset[index]["input_ids"][0]) for index in range(9)]

    assert len(starts) == len(set(starts))
    assert set(starts) == set(range(0, 33, 4))


def test_rank_streams_are_disjoint_within_global_epoch(tmp_path: Path) -> None:
    # N=4 and stride=3 over 55 tokens produce exactly 18 blocks.  Taking six
    # local samples on each of three ranks covers global positions 0..17.
    path = _write_sequential_shard(tmp_path / "train.bin", token_count=55)
    rank_starts = []
    for rank in range(3):
        dataset = _dataset(
            path,
            sequence_length=4,
            samples=6,
            rank=rank,
            world_size=3,
        )
        rank_starts.append(
            {int(dataset[index]["input_ids"][0]) for index in range(6)}
        )

    assert rank_starts[0].isdisjoint(rank_starts[1])
    assert rank_starts[0].isdisjoint(rank_starts[2])
    assert rank_starts[1].isdisjoint(rank_starts[2])
    assert set.union(*rank_starts) == set(range(0, 52, 3))


def test_stride_shares_context_but_not_shifted_targets(tmp_path: Path) -> None:
    path = _write_sequential_shard(tmp_path / "train.bin", token_count=10)
    dataset = _dataset(path, sequence_length=4, samples=3)
    blocks = sorted(
        tuple(int(token) for token in dataset[index]["input_ids"])
        for index in range(3)
    )

    assert blocks == [
        (0, 1, 2, 3),
        (3, 4, 5, 6),
        (6, 7, 8, 9),
    ]
    target_sets = [set(block[1:]) for block in blocks]
    assert target_sets[0].isdisjoint(target_sets[1])
    assert target_sets[0].isdisjoint(target_sets[2])
    assert target_sets[1].isdisjoint(target_sets[2])
    assert set.union(*target_sets) == set(range(1, 10))


def test_memmap_cache_is_bounded_and_lru(tmp_path: Path) -> None:
    shard_count = MAX_OPEN_SHARDS_PER_WORKER + 3
    paths = [
        _write_sequential_shard(tmp_path / f"train_{index:05d}.bin", token_count=4)
        for index in range(shard_count)
    ]
    dataset = StatelessRandomBlockDataset(
        paths,
        sequence_length=4,
        dtype="uint16",
        samples=shard_count,
        seed=137,
        rank=0,
    )

    # Open every physical shard directly so this test targets descriptor-cache
    # behavior independently of the permutation order.
    for shard in range(shard_count):
        assert int(dataset._tensor_slice(shard, 0)[0]) == 0
        assert len(dataset._array_cache) <= MAX_OPEN_SHARDS_PER_WORKER

    assert len(dataset._array_cache) == MAX_OPEN_SHARDS_PER_WORKER
    assert set(dataset._array_cache) == set(
        range(shard_count - MAX_OPEN_SHARDS_PER_WORKER, shard_count)
    )
