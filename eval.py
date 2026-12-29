import json
import numpy as np

def evaluate_retrieval(eval_set, chunks, collection, bm25, embed_model, hybrid_search_fn, top_k=5):
    hits = []
    reciprocal_ranks = []

    for item in eval_set:
        results = hybrid_search_fn(
            query=item["article"] + " " + item["query"],
            chunks=chunks,
            collection=collection,
            bm25=bm25,
            embed_model=embed_model,
            top_k=top_k
        )
        retrieved_pages = [r["page"] for r in results]
        relevant = set(item["relevant_pages"])

        # Hit Rate@K
        hits.append(1 if any(p in relevant for p in retrieved_pages) else 0)

        # MRR
        rr = 0.0
        for rank, page in enumerate(retrieved_pages, start=1):
            if page in relevant:
                rr = 1.0 / rank
                break
        reciprocal_ranks.append(rr)

    return {
        f"HitRate@{top_k}": round(float(np.mean(hits)), 3),
        "MRR": round(float(np.mean(reciprocal_ranks)), 3)
    }
