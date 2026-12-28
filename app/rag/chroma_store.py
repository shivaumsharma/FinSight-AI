"""
Persistent Chroma Vector Store

Stores:

- embeddings
- documents
- metadata

Supports:

- persistent storage
- metadata filtering
- hybrid retrieval (BM25 + embeddings, see hybrid_search.py)
"""

import os
import chromadb

from sentence_transformers import SentenceTransformer

from app.rag.hybrid_search import bm25_rank, reciprocal_rank_fusion

# How many candidates each ranker contributes before fusion.
HYBRID_CANDIDATES = 50

# Process-wide singleton cache, mirroring app/core/llm_provider.py.
# ChromaVectorStore is reconstructed fresh (via a new RAGPipeline())
# inside RAGTool.run() on every single request, so without this the
# embedding model gets reloaded from disk on every query.
_shared_embedding_models = {}


def _get_shared_embedding_model(name):
    if name not in _shared_embedding_models:
        _shared_embedding_models[name] = SentenceTransformer(name)
    return _shared_embedding_models[name]


class ChromaVectorStore:

    def __init__(
        self,
        collection_name="financial_transcripts",
        embedding_model="BAAI/bge-base-en-v1.5",
        persist_directory="vector_db"
    ):

        self.embedding_model = _get_shared_embedding_model(
            embedding_model
        )

        os.makedirs(persist_directory, exist_ok=True)

        self.client = chromadb.PersistentClient(
            path=persist_directory
        )

        self.collection = self.client.get_or_create_collection(
            name=collection_name
        )

    #############################################################

    def add_documents(self, chunks):

        if len(chunks) == 0:
            return

        documents = [chunk.text for chunk in chunks]

        ids = [chunk.chunk_id for chunk in chunks]

        metadatas = [chunk.metadata for chunk in chunks]

        embeddings = self.embedding_model.encode(
            documents,
            normalize_embeddings=True
        ).tolist()

        # Scoped to this batch's own company rather than fetching
        # every id in the whole collection -- as more tickers get
        # ingested over a session's lifetime, a global fetch here
        # gets steadily slower for no benefit, since chunk IDs are
        # namespaced by company and can't collide across companies.
        companies = {meta.get("company") for meta in metadatas}
        existing = set()
        for company in companies:
            existing |= set(
                self.collection.get(where={"company": company})["ids"]
            )

        new_documents = []
        new_embeddings = []
        new_ids = []
        new_metadata = []

        for doc, emb, idx, meta in zip(
            documents,
            embeddings,
            ids,
            metadatas
        ):

            if idx not in existing:

                new_documents.append(doc)
                new_embeddings.append(emb)
                new_ids.append(idx)
                new_metadata.append(meta)

        if len(new_ids):

            self.collection.add(

                documents=new_documents,

                embeddings=new_embeddings,

                ids=new_ids,

                metadatas=new_metadata

            )

    #############################################################

    def query_documents(

        self,

        query,

        n_results=10,

        where=None

    ):

        query_embedding = self.embedding_model.encode(

            query,

            normalize_embeddings=True

        ).tolist()

        results = self.collection.query(

            query_embeddings=[query_embedding],

            n_results=n_results,

            where=where

        )

        return results

    #############################################################

    def query_hybrid(self, query, n_results=10, where=None):
        """Embedding and BM25 rankings merged with reciprocal rank fusion. Same return shape as
        query_documents (minus distances, which a fused rank does not have)."""
        stored = self.collection.get(where=where, include=["documents", "metadatas"])
        ids = stored["ids"]
        if not ids:
            return {"ids": [[]], "documents": [[]], "metadatas": [[]]}

        depth = max(HYBRID_CANDIDATES, n_results)
        dense = self.query_documents(query, n_results=min(depth, len(ids)), where=where)["ids"][0]
        keyword = bm25_rank(query, ids, stored["documents"])[:depth]

        by_id = {i: (doc, meta) for i, doc, meta in zip(ids, stored["documents"], stored["metadatas"])}
        # A concurrent re-ingest can replace chunks between the two reads above; skip ids we no longer hold text for.
        fused = [i for i in reciprocal_rank_fusion([dense, keyword]) if i in by_id][:n_results]
        return {
            "ids": [fused],
            "documents": [[by_id[i][0] for i in fused]],
            "metadatas": [[by_id[i][1] for i in fused]],
        }

    #############################################################

    def count(self):

        return self.collection.count()

    #############################################################

    def company_has_documents(self, company):
        """
        Whether this specific company already has chunks stored --
        NOT whether the collection as a whole is non-empty. Using a
        global count() to decide "already ingested" caused chunk IDs
        to collide across companies whenever company/quarter weren't
        threaded through to the chunker (they previously weren't),
        silently dropping every company's chunks after the first one
        ever ingested.
        """

        existing = self.collection.get(
            where={"company": company},
            limit=1,
        )

        return len(existing.get("ids", [])) > 0

    #############################################################

    def get_ingested_accession(self, company):
        """
        The accession_number stamped on this company's currently-
        stored chunks (every chunk from one ingestion shares the same
        one), or None if nothing is stored. Lets a caller detect that
        a NEWER filing has become available since this company was
        last ingested -- company_has_documents() above only answers
        "does anything exist," which is what let a company's data
        silently freeze at whichever filing was current the first
        time it was ever queried, with no way to notice a newer one
        later. Returns None (not "") for a pre-fix ingestion whose
        chunks predate this metadata field existing, which correctly
        treats them as "unknown vintage" rather than falsely matching.
        """
        existing = self.collection.get(where={"company": company}, limit=1)
        metadatas = existing.get("metadatas", [])
        if not metadatas:
            return None
        return metadatas[0].get("accession_number") or None

    #############################################################

    def delete_company_documents(self, company):
        """
        Removes all stored chunks for a company -- used when a newer
        filing is available and should REPLACE the stale one, rather
        than accumulating every filing a company has ever had under
        one ticker forever.
        """
        self.collection.delete(where={"company": company})

    #############################################################

    def reset(self):

        self.client.delete_collection(

            self.collection.name

        )

        self.collection = self.client.get_or_create_collection(

            self.collection.name

        )