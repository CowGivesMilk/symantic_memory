# symantic_memory [semantic memory]

A local, persistent semantic memory system for a chat assistant, written in Python. It remembers what you tell it, finds relevant memories by meaning rather than keywords, and keeps them across restarts. Everything runs on your own machine.

The two AI models (chat and embeddings) come from [Ollama](https://ollama.com). Everything else, including storage, search, deduplication, contradiction handling and ranking, is plain Python, SQLite and NumPy.

---

## Table of contents

1. [Features](#features)
2. [How it works](#how-it-works)
3. [Requirements](#requirements)
4. [Installation](#installation)
5. [Project structure](#project-structure)
6. [Usage](#usage)
7. [Module reference](#module-reference)
8. [Data model](#data-model)
9. [Configuration and tuning](#configuration-and-tuning)
10. [Troubleshooting](#troubleshooting)
11. [Known limitations](#known-limitations)
12. [Roadmap](#roadmap)

---

## Features

- **Semantic search.** Finds memories by meaning. "What graphics card do I have?" matches "The user's GPU is an RX 6600 XT" even though the wording differs.
- **Automatic memory extraction.** A local LLM reads each message and saves only durable facts, preferences, plans and decisions, rewritten as short standalone sentences.
- **Persistent storage.** Memories live in a single SQLite file and survive restarts.
- **Deduplication.** Saying the same thing twice does not create two memories.
- **Contradiction handling.** If a new fact replaces an old one ("I switched to day shifts"), the outdated memory is removed.
- **Smart ranking.** Results are ranked by similarity, recency and importance, not similarity alone.
- **Fully local.** No cloud services, no API keys, no data leaving your machine.
- **Transparent.** You can list and delete everything the system has stored about you.

---

## How it works

Every message goes through two paths: a **retrieval** path before the reply, and a **memory** path after it.

```
                    +--------------------+
   your message --> |  ranked_search()   | --> top memories
                    +--------------------+          |
                              ^                     v
                              |            +------------------+
                     +----------------+    |  system prompt   |
                     | SQLite store   |    |  + recent chat   |
                     | text + vectors |    |  + your message  |
                     +----------------+    +------------------+
                              ^                      |
                              |                      v
                              |              Qwen streams reply
                              |                      |
                    +--------------------+           |
                    |    remember()      | <---------+
                    | extract -> embed   |   (after the reply,
                    | -> dedupe -> judge |    so it never slows
                    | -> save            |    the answer)
                    +--------------------+
```

### Retrieval path (before the reply)

1. Your message is embedded into a vector using `nomic-embed-text`.
2. That vector is compared against every stored memory vector using cosine similarity.
3. The best candidates are reranked using recency and importance.
4. The top few are placed into the system prompt so the chat model can use them.

### Memory path (after the reply)

1. The chat model reads your message and extracts any facts worth keeping.
2. Each fact is embedded into a vector.
3. The new vector is compared with existing memories:
   - Almost identical: skipped as a duplicate.
   - Related but not identical: the chat model judges whether it is the `same`, an `update` that replaces the old memory, or `different`.
   - Otherwise: saved as a new memory.

### Short-term vs long-term memory

| | Short-term | Long-term |
|---|---|---|
| What | The last few chat messages | Extracted facts |
| Stored in | A Python list | SQLite (`memory.db`) |
| Survives restart | No | Yes |
| Size | `MAX_HISTORY` messages (default 8) | Unlimited |
| Purpose | Follow the current conversation | Remember you across conversations |

### Why cosine similarity is a dot product

Every vector is normalised to length 1 when it is created. For unit-length vectors, cosine similarity equals the dot product, so scoring all memories at once is a single NumPy matrix multiplication.

---

## Requirements

- Python 3.10 or newer
- [Ollama](https://ollama.com) installed and running
- The Python packages `ollama` and `numpy`
- Two Ollama models:
  - `qwen2.5:7b` for chat, extraction and contradiction judging
  - `nomic-embed-text` for embeddings

### Hardware

Developed and tested on:

- 16 GB DDR5 RAM
- AMD RX 6600 XT with 8 GB VRAM
- Arch-based Linux with the Ollama Vulkan build

A 7B model at 4-bit quantization fits in 8 GB of VRAM. On less powerful hardware, swap in a smaller chat model such as `llama3.2:3b` (see [Configuration](#configuration-and-tuning)).

---

## Installation

### 1. Get the code


### 2. Create a virtual environment

On Arch-based systems, use a virtual environment so pip does not conflict with system packages:

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### 3. Pull the models

```bash
ollama pull qwen2.5:7b
ollama pull nomic-embed-text
```

### 4. Check that Ollama is using your GPU

```bash
ollama run qwen2.5:7b "hello"
ollama ps
```

In `ollama ps`, the processor column should show `100% GPU`. If it shows a CPU/GPU split, the model does not fully fit in VRAM. See [Troubleshooting](#troubleshooting).

---

## Project structure

```
semantic-memory/
├── memory_store.py     # SQLite storage layer
├── embedder.py         # Text -> normalised vector, via Ollama
├── search.py           # Brute-force cosine similarity search
├── extract.py          # LLM-based memory extraction
├── memory_manager.py   # Dedup, contradiction handling, ranking
├── chat.py             # Interactive chat loop (entry point)
├── memory.db           # Created on first run
└── README.md
```

---

## Usage

Start the chat:

```bash
python chat.py
```

Talk normally. After each reply, any memories the system saves are printed:

```
You: I'm switching my project from JSON files to SQLite.
AI: That makes sense, SQLite gives you proper querying...
  (saved: The user is switching their project from JSON files to SQLite.)
```

### Commands

| Command | What it does |
|---|---|
| `/memories` | List every stored memory with its id |
| `/forget <id>` | Delete the memory with that id |
| `/quit` | Exit |
| `/commands` | Show these commands |

### Verifying persistence

1. Start the chat and tell it a few things about yourself.
2. Watch the `(saved: ...)` lines appear.
3. Type `/quit` and start the program again, so the short-term history is gone.
4. Ask something that depends on what you said earlier.

If it answers correctly, long-term memory is working.

### Using the modules directly

```python
from memory_store import MemoryStore
from memory_manager import remember, ranked_search

store = MemoryStore("memory.db")

remember(store, "I work night shifts and dislike cilantro.")

for r in ranked_search(store, "What is my work schedule?"):
    print(f"{r['final']:.2f}  {r['text']}")
```

---

## Module reference

### `memory_store.py`

`MemoryStore(db_path="memory.db")` wraps a SQLite database.

| Method | Description |
|---|---|
| `add(text, embedding, importance=0.5)` | Save a memory, returns its id |
| `get(memory_id)` | Fetch one memory as a dict, or `None` |
| `all()` | Fetch every memory as a list of dicts |
| `delete(memory_id)` | Remove a memory |
| `count()` | Number of stored memories |

Embeddings are stored as raw `float32` bytes and returned as NumPy arrays.

### `embedder.py`

`embed(text, kind="document")` returns a unit-length `float32` vector.

`nomic-embed-text` was trained with task prefixes, so use `kind="document"` for text you store and `kind="query"` for text you search with. Keep this consistent.

### `search.py`

`search(store, query, top_k=5, min_score=0.3)` embeds the query, scores it against every stored vector, and returns up to `top_k` memories with a `score` key, dropping anything below `min_score`. This is brute force, which is plenty fast for thousands of memories.

### `extract.py`

`extract_memories(user_message)` asks the chat model for a JSON list of `{text, importance}` objects. It uses a JSON schema and temperature 0 so output is consistent, and it returns an empty list if nothing is worth remembering or if parsing fails.

### `memory_manager.py`

| Function | Description |
|---|---|
| `remember(store, user_message)` | Extract, deduplicate, judge contradictions, and save. Returns the list of saved texts |
| `ranked_search(store, query, top_k=5)` | Fetches 20 candidates, reranks them, returns the top `top_k` |
| `judge(old_text, new_text)` | Asks the chat model for a `same`, `update` or `different` verdict |
| `closest(store, vec)` | Finds the single most similar stored memory |

**Ranking formula:**

```
final = 0.7 * similarity + 0.15 * recency + 0.15 * importance
recency = 0.5 ** (age_in_days / HALF_LIFE_DAYS)
```

### `chat.py`

The interactive loop. It builds the system prompt from the retrieved memories, keeps the short-term history, streams the reply, and calls `remember` afterwards.

---

## Data model

One table, `memories`:

| Column | Type | Description |
|---|---|---|
| `id` | INTEGER, primary key | Auto-incrementing id |
| `text` | TEXT | The memory as a short standalone sentence |
| `embedding` | BLOB | 768 `float32` values (about 3 KB) |
| `created_at` | REAL | Unix timestamp |
| `importance` | REAL | 0 to 1, default 0.5 |

The database is a single file. To back up your memory, copy `memory.db`. To inspect it, open it with the `sqlite3` command-line tool or a viewer such as DB Browser for SQLite. The embedding column appears as unreadable binary, which is normal.

**Note:** the database path is relative, so `memory.db` is created in the folder you run the program from. Run it from a different folder and you will get a fresh, empty database. For a fixed location, pass an absolute path to `MemoryStore`.

---

## Configuration and tuning

All of these are plain constants in the source. The thresholds are starting guesses and should be tuned on your own data.

| Setting | File | Default | Effect |
|---|---|---|---|
| `CHAT_MODEL` | `extract.py` | `qwen2.5:7b` | Model for chat, extraction and judging |
| `EMBED_MODEL` | `embedder.py` | `nomic-embed-text` | Embedding model |
| `MAX_HISTORY` | `chat.py` | `8` | Short-term messages sent to the model (4 exchanges) |
| `top_k` in `ranked_search` call | `chat.py` | `5` | Memories placed in each prompt |
| `min_score` | `search.py` | `0.3` | Minimum similarity for a result |
| `DUPLICATE_THRESHOLD` | `memory_manager.py` | `0.92` | At or above: treated as already known |
| `RELATED_THRESHOLD` | `memory_manager.py` | `0.75` | At or above: model decides if it is an update |
| `HALF_LIFE_DAYS` | `memory_manager.py` | `30` | How fast recency fades |
| Ranking weights | `memory_manager.py` | `0.7 / 0.15 / 0.15` | Similarity / recency / importance |

### Tuning the thresholds

Add a print inside `remember` to see real similarity scores:

```python
print(f"closest score: {score:.2f}")
```

- If an update ("switched to day shifts") is never recognised, its score is probably below `RELATED_THRESHOLD`. Lower it a little.
- If unrelated facts are being dropped as duplicates, raise `DUPLICATE_THRESHOLD`.

### Using a smaller chat model

Change `CHAT_MODEL` in `extract.py` to a model that fits your hardware, for example:

```python
CHAT_MODEL = "llama3.2:3b"
```

Smaller models extract and judge less reliably, so expect to adjust the prompts.

---

## Known limitations

- **Only the closest old memory is checked** for duplicates and contradictions. If one new fact contradicts two old ones, only one is handled.
- **The judge is a 7B model** and can be wrong. Deleting on `update` is destructive and not recoverable.
- **Search is brute force.** The whole embedding matrix is rebuilt on every search. Fine for thousands of memories, wasteful beyond that.
- **Only the user's messages are mined for memories**, not the assistant's replies.
- **Memories are never merged or summarised**, so the store grows without bound.
- **Ranking weights and thresholds are hand-tuned guesses.**
