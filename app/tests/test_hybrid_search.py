"""Unit tests for BM25, rank fusion and the hybrid path. The vector store runs on a fake Chroma collection."""

import importlib.util
import json
import sys
import types
from pathlib import Path

import pytest

# Same stand-ins as test_rag.py: CI does not install the model stack.
if importlib.util.find_spec("chromadb") is None:
    sys.modules.setdefault("chromadb", types.ModuleType("chromadb"))
if importlib.util.find_spec("sentence_transformers") is None:
    fake_st = types.ModuleType("sentence_transformers")
    fake_st.SentenceTransformer = object
    sys.modules.setdefault("sentence_transformers", fake_st)

from app.evaluation.retrieval_labels import QUERIES, RELEVANT_BY_QUERY, RELEVANT_CHUNKS_BY_QUERY
from app.rag.chroma_store import ChromaVectorStore
from app.rag.hybrid_search import bm25_rank, bm25_scores, reciprocal_rank_fusion, tokenize
from app.rag.rag_pipeline import RAGPipeline, resolve_retrieval_mode
from app.rag.Text_chunker import FinancialTranscriptChunker


def test_tokenize_normalizes_case_and_thousands_separators():
    assert tokenize("Revenue was $1,234.5M, non-GAAP") == ["revenue", "was", "1234.5m", "non-gaap"]


@pytest.mark.parametrize("text", ["", None, "   ", "$ % !!"])
def test_tokenize_handles_text_without_words(text):
    assert tokenize(text) == []


def test_bm25_ranks_the_rare_exact_term_first_and_drops_non_matches():
    docs = ["the revenue grew", "the revenue and the EBITDA grew", "unrelated words"]
    assert bm25_rank("ebitda revenue", ["a", "b", "c"], docs) == ["b", "a"]


def test_bm25_prefers_the_shorter_of_two_equal_matches():
    scores = bm25_scores("buyback", ["buyback announced", "buyback " + "filler " * 50])
    assert scores[0] > scores[1] > 0


@pytest.mark.parametrize("query,docs", [("", ["text"]), ("word", []), ("word", ["", ""]), ("missing", ["text"])])
def test_bm25_degenerate_inputs_rank_nothing(query, docs):
    assert bm25_rank(query, [str(i) for i in range(len(docs))], docs) == []


def test_rrf_rewards_agreement_over_a_single_first_place():
    assert reciprocal_rank_fusion([["a", "b"], ["c", "b"]])[0] == "b"


def test_rrf_keeps_the_first_ranking_when_the_other_is_empty():
    assert reciprocal_rank_fusion([["a", "b", "c"], []]) == ["a", "b", "c"]


class _FakeCollection:
    """get/query over a list of (id, text). `dense_order` is what the embedding search would return."""

    def __init__(self, rows, dense_order):
        self.rows, self.dense_order = dict(rows), dense_order

    def get(self, where=None, include=None):
        return {"ids": list(self.rows), "documents": list(self.rows.values()),
                "metadatas": [{"company": where["company"]} for _ in self.rows]}

    def query(self, query_embeddings, n_results, where):
        return {"ids": [self.dense_order[:n_results]]}


def _store(rows, dense_order):
    store = ChromaVectorStore.__new__(ChromaVectorStore)
    store.collection = _FakeCollection(rows, dense_order)
    vector = types.SimpleNamespace(tolist=lambda: [0.0])
    store.embedding_model = types.SimpleNamespace(encode=lambda *a, **k: vector)
    return store


def test_query_hybrid_promotes_a_keyword_match_the_embeddings_ranked_last():
    rows = [("1", "general outlook"), ("2", "other matters"), ("3", "antitrust fine")]
    result = _store(rows, ["1", "2", "3"]).query_hybrid("antitrust", n_results=2, where={"company": "X"})
    assert result["ids"] == [["3", "1"]]
    assert result["documents"] == [["antitrust fine", "general outlook"]]
    assert result["metadatas"] == [[{"company": "X"}] * 2]


def test_query_hybrid_on_a_company_with_nothing_stored():
    result = _store([], []).query_hybrid("anything", where={"company": "X"})
    assert result == {"ids": [[]], "documents": [[]], "metadatas": [[]]}


def test_query_hybrid_survives_a_reingest_between_its_two_reads():
    result = _store([("old", "revenue")], ["new", "old"]).query_hybrid("revenue", where={"company": "X"})
    assert result["ids"] == [["old"]]


def test_retrieval_mode_default_env_and_validation(monkeypatch):
    monkeypatch.delenv("RETRIEVAL_MODE", raising=False)
    assert resolve_retrieval_mode() == "dense"
    monkeypatch.setenv("RETRIEVAL_MODE", " Hybrid ")
    assert resolve_retrieval_mode() == "hybrid"
    assert resolve_retrieval_mode("dense") == "dense"
    with pytest.raises(ValueError):
        resolve_retrieval_mode("bm25")


@pytest.mark.parametrize("mode", ["dense", "hybrid"])
def test_query_pipeline_uses_the_requested_search(mode):
    def search(name):
        return lambda query, n_results, where: {"documents": [[name]], "metadatas": [[where]]}

    pipeline = RAGPipeline.__new__(RAGPipeline)
    pipeline.vector_store = types.SimpleNamespace(query_documents=search("dense"), query_hybrid=search("hybrid"))
    assert pipeline.query_pipeline("q", ticker="AAPL", mode=mode) == [{"text": mode, "metadata": {"company": "AAPL"}}]


def test_benchmark_labels_point_at_real_chunks_of_the_frozen_filings():
    path = Path(__file__).resolve().parents[1] / "evaluation" / "retrieval_corpus.json"
    corpus = json.loads(path.read_text(encoding="utf-8"))
    for q in QUERIES:
        filing = corpus[q["ticker"]]
        chunks = FinancialTranscriptChunker(company=q["ticker"], quarter=filing["filing_date"]).chunk_text(filing["text"])
        labels = RELEVANT_CHUNKS_BY_QUERY[q["id"]]
        assert len(labels) == len(RELEVANT_BY_QUERY[q["id"]])
        assert all(0 <= i < len(chunks) for i in labels)
