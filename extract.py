import json
import ollama

CHAT_MODEL = "qwen2.5:7b"

SYSTEM_PROMPT = """You extract long-term memories from a conversation.

Rules:
- Only extract durable facts, preferences, plans or decisions the user stated.
- Ignore greetings, small talk, questions, and anything temporary.
- Write each memory as one short, standalone sentence that makes sense without the conversation. Start with "The user".
- Give each an importance from 0 to 1 (0.3 minor, 0.5 normal, 0.8 very important).
- If nothing is worth remembering, return an empty list.
- Extract every seperate facts as standalone memories
- Examples of two facts in one statement: "I use Arch-based linux distro and do everything in it." Two facts could be "The user uses Arch-based linux distro" and "User uses Arch-based linux distro for everything" 
Return JSON like: {"memories": [{"text": "...", "importance": 0.5}]}"""

SCHEMA = {
    "type": "object",
    "properties": {
        "memories": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "text": {"type": "string"},
                    "importance": {"type": "number"},
                },
                "required": ["text", "importance"],
            },
        }
    },
    "required": ["memories"],
}


def extract_memories(user_message):
    response = ollama.chat(
        model=CHAT_MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_message},
        ],
        format=SCHEMA,
        options={"temperature": 0},
    )
    try:
        data = json.loads(response["message"]["content"])
        memories = data.get("memories", [])
    except (json.JSONDecodeError, KeyError, TypeError):
        return []

    cleaned = []
    for m in memories:
        text = str(m.get("text", "")).strip()
        if text:
            importance = min(max(float(m.get("importance", 0.5)), 0.0), 1.0)
            cleaned.append({"text": text, "importance": importance})
    return cleaned