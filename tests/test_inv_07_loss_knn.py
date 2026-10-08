"""Invariante 7: perda e KNN vetorizados equivalem às versões em loop Python do hgcl-elliptic.

As referências abaixo são cópias literais da lógica de `hgcl.studies.s003.{models,positives}`.
"""
import torch
import torch.nn.functional as F

from elab.methods.contrastive import knn_edges, multi_positive_loss, positive_mask, positive_pairs


def _ref_knn(x, k):
    sim = F.normalize(x, dim=1) @ F.normalize(x, dim=1).T
    rows = []
    for a in range(x.shape[0]):
        cand = [i for i in range(x.shape[0]) if i != a]
        cand.sort(key=lambda i: -float(sim[a, i]))
        rows.append(tuple(cand[:k]))
    return rows


def _ref_sets(n, edge_index, knn):
    succ = [set() for _ in range(n)]
    for s, t in edge_index.T.tolist():
        succ[s].add(t)
    universe = set(range(n))
    pos = [frozenset({a, *succ[a], *knn[a]}) for a in range(n)]
    neg = [frozenset(universe - p) for p in pos]
    return pos, neg


def _ref_loss(left, right, pos, neg, tau):
    def directional(anchor, target):
        sim = F.normalize(anchor, dim=1) @ F.normalize(target, dim=1).T / tau
        losses = []
        for i in range(len(pos)):
            if not neg[i]:
                continue
            cand = sorted(pos[i] | neg[i])
            p = sorted(pos[i])
            losses.append(torch.logsumexp(sim[i, cand], 0) - torch.logsumexp(sim[i, p], 0))
        return torch.stack(losses).mean()
    return 0.5 * (directional(left, right) + directional(right, left))


def _graph(seed, n=60, e=90):
    g = torch.Generator().manual_seed(seed)
    ei = torch.randint(0, n, (2, e), generator=g)
    ei = ei[:, ei[0] != ei[1]]
    return torch.randn(n, 12, generator=g), torch.unique(ei, dim=1)


def test_knn_matches_reference():
    x, _ = _graph(0)
    edges = knn_edges(x, 10)
    ref = _ref_knn(x, 10)
    for a in range(x.shape[0]):
        assert set(edges[1, edges[0] == a].tolist()) == set(ref[a])


def test_loss_and_gradient_match_reference():
    for seed in range(3):
        x, ei = _graph(seed)
        n = x.shape[0]
        knn = knn_edges(x, 10)
        knn_rows = [tuple(knn[1, knn[0] == a].tolist()) for a in range(n)]
        pos, neg = _ref_sets(n, ei, knn_rows)
        mask = positive_mask(n, positive_pairs(n, ei, knn, neighbors="successors"))
        left = torch.randn(n, 16, requires_grad=True)
        right = torch.randn(n, 16, requires_grad=True)
        new = multi_positive_loss(left, right, mask, tau=0.2)
        (g_new,) = torch.autograd.grad(new, left)
        ref = _ref_loss(left, right, pos, neg, 0.2)
        (g_ref,) = torch.autograd.grad(ref, left)
        assert torch.allclose(new, ref, atol=1e-5)
        assert torch.allclose(g_new, g_ref, atol=1e-6)


def test_both_directions_includes_predecessors():
    ei = torch.tensor([[0], [1]])
    pairs = positive_pairs(3, ei, torch.empty((2, 0), dtype=torch.long), neighbors="both")
    assert {(0, 1), (1, 0), (0, 0), (1, 1), (2, 2)} == set(map(tuple, pairs.T.tolist()))
