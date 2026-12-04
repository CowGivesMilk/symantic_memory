import numpy as np
from embedder import embed

def search(store, query, top_k=5, min_score = 0.3):
    """Returns up to top_k memories most similar to the query.
    Each result is the memory dict plus a "score" key.
    """

    memories = store.all()
    if not memories:
        return []
    matrix = np.stack([m["embedding"] for m in memories])
    q = embed(query, kind="query")
    scores = matrix @ q
    order = np.argsort(scores)[::-1][:top_k]
    results = []
    for i in order:
        if scores[i] < min_score:
            break
        results.append({**memories[i], "score": float(scores[i])})
    return results

