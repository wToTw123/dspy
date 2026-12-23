import sys
from unittest.mock import MagicMock

import pytest

from dspy.dsp.colbertv2 import ColBERTv2RetrieverLocal


@pytest.fixture
def retriever(monkeypatch):
    torch = MagicMock()
    torch.cuda.is_available.return_value = False
    torch.tensor.side_effect = lambda values, dtype: MagicMock(to=lambda device: values)
    monkeypatch.setitem(sys.modules, "torch", torch)

    def search(query, k, filter_fn=None):
        pids = [0, 1, 2]
        if filter_fn is not None:
            pids = filter_fn(pids)
        pids = pids[:k]
        return pids, list(range(1, len(pids) + 1)), [0.9] * len(pids)

    retriever = ColBERTv2RetrieverLocal.__new__(ColBERTv2RetrieverLocal)
    retriever.searcher = MagicMock()
    retriever.searcher.search.side_effect = search
    retriever.searcher.collection = ["first", "second", "third"]
    return retriever


def test_empty_filter_skips_search(retriever):
    assert retriever("query", filtered_pids=[]) == []
    retriever.searcher.search.assert_not_called()


@pytest.mark.parametrize("kwargs", [{}, {"filtered_pids": None}])
def test_unrestricted_search(retriever, kwargs):
    assert [r.pid for r in retriever("query", k=3, **kwargs)] == [0, 1, 2]
    retriever.searcher.search.assert_called_once_with("query", k=3)


@pytest.mark.parametrize("allowed, expected", [([1], [1]), ([0, 2], [0, 2]), ([99], [])])
def test_nonempty_filter_restricts_passages(retriever, allowed, expected):
    results = retriever("query", filtered_pids=allowed)
    assert [result.pid for result in results] == expected
    retriever.searcher.search.assert_called_once()
