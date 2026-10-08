"""Invariante 5: orçamentos aninhados, estratificados e com a validação dentro do orçamento."""
from elab.splits import build_budget


def _labels():
    return {f"i{n}": 1 for n in range(50)} | {f"l{n}": 0 for n in range(500)}


def test_nested_and_disjoint():
    labels = _labels()
    previous = None
    for fraction in (0.01, 0.05, 0.10, 1.0):
        b = build_budget(labels, seed=11, fraction=fraction)
        assert not (b.fit_ids & b.validation_ids)
        assert b.refit_ids == b.fit_ids | b.validation_ids
        assert {labels[t] for t in b.fit_ids} == {0, 1}
        if previous is not None:
            assert previous.fit_ids <= b.fit_ids and previous.validation_ids <= b.validation_ids
        previous = b


def test_full_budget_uses_everything():
    labels = _labels()
    assert build_budget(labels, seed=23, fraction=1.0).refit_ids == set(labels)
