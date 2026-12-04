import numpy as np
import ollama

EMBED_MODEL = "nomic-embed-text"

def embed(text, kind="document"):
    """Returns a unit-length float32 vector for the text.
        Kind is "document" for things you store, "query" for things you search with.

        nomic-embed-text was trained with these prefixes and works better with them. 
    """

    prefix = "search_document " if kind == "document" else "search_query: "
    response = ollama.embed(model=EMBED_MODEL, input=prefix + text)
    vec = np.asarray(response["embeddings"][0], dtype=np.float32)
    norm = np.linalg.norm(vec)
    return vec / norm if norm > 0 else vec
