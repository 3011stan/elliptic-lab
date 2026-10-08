"""Invariante 10: a partição de `random_groups` é fixa por seed da célula."""
import torch

from elab.methods.contrastive import block_columns

BLOCKS = [(0, 93), (93, 165), (165, 182)]


def _groups(partition_seed):
    seen = set()
    for application in range(200):
        seen.add(tuple(block_columns(BLOCKS, policy="random_groups", seed=application, partition_seed=partition_seed).tolist()))
    return seen


def test_partition_fixed_within_seed_and_varies_across_seeds():
    a = _groups(11)
    assert len(a) == 3  # só 3 grupos possíveis: a partição não muda entre aplicações
    assert sorted(len(g) for g in a) == [17, 72, 93]
    assert a != _groups(23)


def test_functional_blocks_are_contiguous():
    for application in range(20):
        cols = block_columns(BLOCKS, policy="functional_blocks", seed=application, partition_seed=0)
        assert (cols[0].item(), cols[-1].item() + 1) in BLOCKS
