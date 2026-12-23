import sys
from unittest.mock import MagicMock

import pytest

from dspy.dsp.colbertv2 import ColBERTv2RetrieverLocal


@pytest.fixture
def retriever(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", MagicMock())
    retriever = ColBERTv2RetrieverLocal.__new__(ColBERTv2RetrieverLocal)
    retriever.searcher = MagicMock()
    retriever.searcher.search.return_value = ([0], [1], [0.9])
    retriever.searcher.collection = ["a passage"]
    return retriever


def test_empty_filter_skips_search(retriever):
    assert retriever("query", filtered_pids=[]) == []
    retriever.searcher.search.assert_not_called()


@pytest.mark.parametrize("kwargs", [{}, {"filtered_pids": None}])
def test_unrestricted_search(retriever, kwargs):
    assert retriever("query", k=1, **kwargs)[0].pid == 0
    retriever.searcher.search.assert_called_once_with("query", k=1)


def test_nonempty_filter_is_forwarded(retriever):
    assert retriever("query", filtered_pids=[0])[0].pid == 0
    assert callable(retriever.searcher.search.call_args.kwargs["filter_fn"])
