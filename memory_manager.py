import json
import time
import numpy as np
import ollama
from embedder import embed
from extract import extract_memories, CHAT_MODEL
from search import search

DUPLICATE_THRESHOLD = 0.92
RELATED_THRESHOLD = 0.75# at or above: treat as already known
# at or above: ask Qwen whether it is an update
HALF_LIFE_DAYS = 30# recency halves every 30 days
JUDGE_PROMPT = """
You compare two memories about the user: an OLD one already stored and a NEW one just learned.
    Give one verdict:
    - same: the new memory says the same thing as the old one.
    - update: the new memory contradicts or replaces the old one because the
    situation changed.
    - different: they are about different things and can both be true.
    Return JSON like {"verdict": "same"}."""

JUDGE_SCHEMA = {
    "type": "object",
    "properties": {"verdict": {"type": "string", "enum": ["same", "update",
    "different"]}},
    "required": ["verdict"],
}

def judge(old_text, new_text):
    response = ollama.chat(
        model=CHAT_MODEL,
        messages=[
            {"role": "system", "content": JUDGE_PROMPT},
            {"role": "user", "content": f"OLD: {old_text}\nNEW: {new_text}"},
        ],
        format=JUDGE_SCHEMA,
        options={"temperature": 0},
    )
    try:
        return json.loads(response["message"]["content"])["verdict"]
    except (json.JSONDecodeError, KeyError, TypeError):
        return "different"

def closest(store, vec):
    """Return (closest_memory, score), or (None, 0.0) if the store is empty."""
    memories = store.all()
    if not memories:
        return None, 0.0
    matrix = np.stack([m["embedding"] for m in memories])
    scores = matrix @ vec
    i = int(np.argmax(scores))
    return memories[i], float(scores[i])

def remember(store, user_message):
    """Extract memories from a message and save the ones that are new."""
    saved = []
    for m in extract_memories(user_message):
        vec = embed(m["text"], kind="document")
        old, score = closest(store, vec)
        if old is not None and score >= DUPLICATE_THRESHOLD:
            continue
        if old is not None and score >= RELATED_THRESHOLD:
            verdict = judge(old["text"], m["text"])
            if verdict == "same":
                continue
            if verdict == "update":
                store.delete(old["id"])
        store.add(m["text"], vec, m["importance"])
        saved.append(m["text"])
    return saved

def ranked_search(store, query, top_k=5):
    """Search, then rerank by similarity, recency and importance."""
    candidates = search(store, query, top_k=20, min_score=0.3)
    now = time.time()
    for c in candidates:
        age_days = (now - c["created_at"]) / 86400
        recency = 0.5 ** (age_days / HALF_LIFE_DAYS)
        c["final"] = 0.7 * c["score"] + 0.15 * recency + 0.15 * c["importance"]
    candidates.sort(key=lambda c: c["final"], reverse=True)
    return candidates[:top_k]