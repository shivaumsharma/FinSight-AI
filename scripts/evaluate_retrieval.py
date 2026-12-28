"""
evaluate_retrieval.py

Compares three ways of picking evidence for a report: embeddings only ("dense"), embeddings + BM25
("hybrid"), and embeddings re-ranked by a cross-encoder. Results and the decision are in EVALUATION.md
section 2.

1. Hand-labeled set (decides what ships): 7 questions over 5 companies, run through the production path
   (QueryClassifier -> RetrievalPlanner -> RAGPipeline.query_pipeline) on the filings frozen in
   app/evaluation/retrieval_corpus.json. Needs no network once the models are cached.
2. Question/passage pairs (supporting evidence, bigger sample): 328 LLM-written questions from
   scripts/embedding_training_pairs.jsonl, each with the one passage it was written from. The questions
   share words with their passage, which flatters BM25, so this set does not decide anything alone.

Recall is against judged passages only. "Unjudged" counts top-5 passages nobody has labeled; they are
scored as not relevant.
"""

import json
import math
import random
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.evaluation.retrieval_labels import QUERIES, RELEVANT_CHUNKS_BY_QUERY
from app.rag.chroma_store import ChromaVectorStore
from app.rag.rag_pipeline import RAGPipeline
from app.rag.reranker import EvidenceReranker
from app.rag.Text_chunker import FinancialTranscriptChunker, TranscriptChunk
from app.reasoning.query_classifier import QueryClassifier
from app.reasoning.retrieval_planner import RetrievalPlanner

ROOT = Path(__file__).resolve().parent.parent
CORPUS_PATH = ROOT / "app" / "evaluation" / "retrieval_corpus.json"
PAIRS_PATH = ROOT / "scripts" / "embedding_training_pairs.jsonl"

K = 5  # passages a report actually uses (rag_tool.TOP_K_EVIDENCE)
POOL = 20  # depth the hand labels were judged to
METRICS = [("Precision@5", "precision_at_5"), ("Recall@pool", "recall_at_pool"), ("NDCG@5", "ndcg_at_5"), ("MRR", "mrr")]


def dcg(relevances):
    return sum(rel / math.log2(idx + 2) for idx, rel in enumerate(relevances))


def ndcg_at_k(ranked_relevances, k, n_relevant=None):
    """n_relevant: how many relevant items exist. Without it the ideal only counts those retrieved."""
    n_relevant = sum(ranked_relevances) if n_relevant is None else n_relevant
    if n_relevant == 0:
        return None  # nothing relevant exists: undefined, not zero
    return dcg(ranked_relevances[:k]) / dcg([1] * min(n_relevant, k))


def reciprocal_rank(ranked_relevances):
    for idx, rel in enumerate(ranked_relevances):
        if rel:
            return 1.0 / (idx + 1)
    return 0.0


def evaluate_ranking(ranked_ids, relevant_ids):
    relevances = [1 if cid in relevant_ids else 0 for cid in ranked_ids]
    top_k = relevances[:K]
    return {
        "precision_at_5": sum(top_k) / len(top_k) if top_k else None,
        "recall_at_pool": sum(relevances) / len(relevant_ids) if relevant_ids else None,
        "ndcg_at_5": ndcg_at_k(relevances, K, len(relevant_ids)),
        "mrr": reciprocal_rank(relevances),
    }


def fmt(x):
    return f"{x:.3f}" if isinstance(x, (int, float)) else "n/a"


def average(results, key):
    values = [r[key] for r in results if r[key] is not None]
    return sum(values) / len(values) if values else None


class PrecomputedQueries:
    """Embeds all the queries in one batch up front; encoding them one at a time is most of the runtime."""

    def __init__(self, model, queries):
        self.vectors = dict(zip(queries, model.encode(queries, normalize_embeddings=True)))

    def encode(self, query, normalize_embeddings=True):
        return self.vectors[query]


def pipeline_over(chunks, directory, name):
    """A real RAGPipeline whose store holds exactly these chunks, separate from the app's vector_db."""
    pipeline = RAGPipeline.__new__(RAGPipeline)  # skip __init__: it opens the app's store and filing clients
    pipeline.vector_store = ChromaVectorStore(collection_name=name, persist_directory=directory)
    pipeline.vector_store.add_documents(chunks)
    return pipeline


def evaluate_labeled(directory):
    corpus = json.loads(CORPUS_PATH.read_text(encoding="utf-8"))
    chunks = []
    for ticker, filing in corpus.items():
        chunker = FinancialTranscriptChunker(
            company=ticker, quarter=filing["filing_date"], accession_number=filing["accession_number"])
        chunks += chunker.chunk_text(filing["text"])
    number = {(c.company, c.text): int(c.chunk_id.rsplit("_", 1)[1]) for c in chunks}
    pipeline = pipeline_over(chunks, directory, "labeled")
    classifier, planner, reranker = QueryClassifier(), RetrievalPlanner(), EvidenceReranker()

    results = {"dense": [], "hybrid": [], "reranked": []}
    print(f"HAND-LABELED SET ({len(QUERIES)} questions)\n")
    print(f"{'Question':<18}{'Mode':<10}{'P@5':>7}{'NDCG@5':>9}{'MRR':>8}{'Unjudged':>10}   Top-5 chunk numbers (* = relevant)")
    for q in QUERIES:
        ticker, relevant = q["ticker"], RELEVANT_CHUNKS_BY_QUERY[q["id"]]
        query = planner.build(q["question"], classifier.classify(q["question"]))
        dense = pipeline.query_pipeline(query, ticker=ticker, n_results=POOL, mode="dense")
        ranked = {
            "dense": dense,
            "hybrid": pipeline.query_pipeline(query, ticker=ticker, n_results=POOL, mode="hybrid"),
            "reranked": reranker.rerank(q["question"], dense, top_k=K),
        }
        judged = {number[(ticker, c["text"])] for c in dense}
        for mode, retrieved in ranked.items():
            ids = [number[(ticker, c["text"])] for c in retrieved]
            scores = evaluate_ranking(ids, relevant)
            results[mode].append(scores)
            unjudged = sum(1 for i in ids[:K] if i not in judged)
            print(f"{q['id']:<18}{mode:<10}{fmt(scores['precision_at_5']):>7}{fmt(scores['ndcg_at_5']):>9}"
                  f"{fmt(scores['mrr']):>8}{unjudged:>10}   " + " ".join(f"{i}{'*' if i in relevant else ''}" for i in ids[:K]))

    print(f"\n{'Mean':<14}" + "".join(f"{mode:>12}" for mode in results))
    for label, key in METRICS:
        print(f"{label:<14}" + "".join(f"{fmt(average(r, key)):>12}" for r in results.values()))


def bootstrap_ci(differences, reps=5000):
    rng = random.Random(0)
    n = len(differences)
    means = sorted(sum(rng.choices(differences, k=n)) / n for _ in range(reps))
    return means[int(0.025 * reps)], means[int(0.975 * reps)]


def evaluate_pairs(directory):
    pairs = [json.loads(line) for line in PAIRS_PATH.read_text(encoding="utf-8").splitlines() if line.strip()]
    passages = {}
    for p in pairs:
        passages.setdefault(p["ticker"], {}).setdefault(p["chunk_text"], len(passages.get(p["ticker"], {})))
    # A company with K passages or fewer always finds the right one in the top 5.
    pairs = [p for p in pairs if len(passages[p["ticker"]]) > K]
    tickers = {p["ticker"] for p in pairs}
    chunks = [
        TranscriptChunk(chunk_id=f"{t}_{i}", speaker="", section="", importance=0.0, text=text, metadata={"company": t})
        for t in tickers for text, i in passages[t].items()
    ]
    pipeline = pipeline_over(chunks, directory, "pairs")

    store = pipeline.vector_store
    store.embedding_model = PrecomputedQueries(store.embedding_model, sorted({p["query"] for p in pairs}))

    scores = {"dense": [], "hybrid": []}
    for p in pairs:
        for mode, rows in scores.items():
            retrieved = pipeline.query_pipeline(p["query"], ticker=p["ticker"], n_results=POOL, mode=mode)
            hits = [int(c["text"] == p["chunk_text"]) for c in retrieved]
            rows.append({"hit_at_1": hits[0], "hit_at_5": sum(hits[:K]), "mrr": reciprocal_rank(hits)})

    print(f"\n\nQUESTION/PASSAGE PAIRS ({len(pairs)} questions, {len(tickers)} companies, {len(chunks)} passages)\n")
    print(f"{'Mean':<14}{'dense':>12}{'hybrid':>12}{'difference':>12}   95% CI (paired bootstrap)")
    for label, key in [("Hit@1", "hit_at_1"), ("Hit@5", "hit_at_5"), ("MRR", "mrr")]:
        diffs = [h[key] - d[key] for d, h in zip(scores["dense"], scores["hybrid"])]
        low, high = bootstrap_ci(diffs)
        print(f"{label:<14}{fmt(average(scores['dense'], key)):>12}{fmt(average(scores['hybrid'], key)):>12}"
              f"{sum(diffs) / len(diffs):>+12.3f}   [{low:+.3f}, {high:+.3f}]")


def main():
    # ChromaDB keeps its files open until exit, which stops Windows deleting them.
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as directory:
        evaluate_labeled(directory)
        evaluate_pairs(directory)


if __name__ == "__main__":
    main()
