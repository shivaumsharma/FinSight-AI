"""
hybrid_search.py

BM25 keyword ranking and reciprocal rank fusion (RRF), used by ChromaVectorStore.query_hybrid().

BM25 is computed per query over one company's chunks (a few hundred at most), so there is no second index
to keep in sync with ChromaDB. k1, b and the RRF constant are the usual published defaults, not tuned:
the labeled set (app/evaluation/retrieval_labels.py) is too small to tune on and still trust.
"""

import math
import re
from collections import Counter
from typing import Dict, List, Sequence

BM25_K1 = 1.2
BM25_B = 0.75
RRF_K = 60

_THOUSANDS_SEPARATOR = re.compile(r"(?<=\d),(?=\d{3})")
_TOKEN = re.compile(r"[a-z0-9]+(?:[.&'’-][a-z0-9]+)*")


def tokenize(text: str) -> List[str]:
    """Lowercase words and numbers. "$1,234" and "1234" match; "non-GAAP" and "10-Q" stay whole."""
    return _TOKEN.findall(_THOUSANDS_SEPARATOR.sub("", (text or "").lower()))


def bm25_scores(query: str, documents: Sequence[str]) -> List[float]:
    """One score per document, in input order. 0.0 means no query term appears in it."""
    doc_terms = [Counter(tokenize(d)) for d in documents]
    lengths = [sum(c.values()) for c in doc_terms]
    total_length = sum(lengths)
    if not total_length:
        return [0.0] * len(documents)

    average_length = total_length / len(documents)
    scores = [0.0] * len(documents)
    for term in set(tokenize(query)):
        document_frequency = sum(1 for c in doc_terms if term in c)
        if not document_frequency:
            continue
        idf = math.log(1 + (len(documents) - document_frequency + 0.5) / (document_frequency + 0.5))
        for i, counts in enumerate(doc_terms):
            tf = counts[term]
            if tf:
                norm = BM25_K1 * (1 - BM25_B + BM25_B * lengths[i] / average_length)
                scores[i] += idf * tf * (BM25_K1 + 1) / (tf + norm)
    return scores


def bm25_rank(query: str, ids: Sequence[str], documents: Sequence[str]) -> List[str]:
    """Ids of documents sharing at least one term with the query, best first."""
    scored = [(score, i) for i, score in enumerate(bm25_scores(query, documents)) if score > 0]
    scored.sort(key=lambda pair: (-pair[0], pair[1]))
    return [ids[i] for _, i in scored]


def reciprocal_rank_fusion(rankings: Sequence[Sequence[str]], k: int = RRF_K) -> List[str]:
    """Merges ranked id lists by summed 1 / (k + rank). Ties go to the earlier list's order."""
    scores: Dict[str, float] = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            scores[item] = scores.get(item, 0.0) + 1.0 / (k + rank)
    return sorted(scores, key=lambda item: -scores[item])
