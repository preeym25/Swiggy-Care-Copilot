"""Session memory (buffer, key facts, and MiniLM vector recall) with context-window guard."""
import re

from src.rag import cosine_sim, get_embedder

MAX_CONTEXT_TOKENS = 150


class Memory:
    """Three-part agent session memory with a 150-token buffer view cap."""

    def __init__(self, max_context_tokens: int = MAX_CONTEXT_TOKENS):
        self.max_context_tokens = max_context_tokens
        self.buffer: list[dict] = []
        self.key_facts: dict = {}
        self.vector_memory: list[dict] = []
        self._user_turn_count = 0

    def _update_key_facts(self, text: str) -> None:
        name_match = re.search(r"\b(?:i am|my name is)\s+([A-Za-z]+)\b", text, flags=re.IGNORECASE)
        if name_match:
            self.key_facts["name"] = name_match.group(1).strip()

        city_match = re.search(r"\bfrom\s+([A-Za-z]+)\b", text, flags=re.IGNORECASE)
        if city_match:
            self.key_facts["city"] = city_match.group(1).strip()

        order_match = re.search(r"\b(ORD\d{6})\b", text, flags=re.IGNORECASE)
        if order_match:
            self.key_facts["last_order_id"] = order_match.group(1).upper()

    def get_fact(self, key: str, default=None):
        """Safely read a key fact with .get() so missing facts never raise KeyError."""
        return self.key_facts.get(key, default)

    def add_user_turn(self, text: str) -> int:
        """Append user turn to buffer, update key facts, and store MiniLM vector with turn number."""
        self._user_turn_count += 1
        turn_num = self._user_turn_count
        self.buffer.append({"role": "user", "text": text})
        self._update_key_facts(text)

        vec = get_embedder().encode([text], show_progress_bar=False)[0]
        self.vector_memory.append({
            "turn_number": turn_num,
            "text": text,
            "vector": vec,
        })
        return turn_num

    def add_ai_turn(self, text: str) -> None:
        """Append AI turn to the conversation buffer."""
        self.buffer.append({"role": "AI", "text": text})

    def recall(self, query: str, k: int = 2, exclude_latest: bool = True) -> list[dict]:
        """Return top-k past user turns most similar to query by cosine similarity."""
        candidates = self.vector_memory[:-1] if exclude_latest and len(self.vector_memory) > 1 else self.vector_memory
        if not candidates:
            return []
        q_vec = get_embedder().encode([query], show_progress_bar=False)[0]
        scored = []
        for item in candidates:
            score = cosine_sim(q_vec, item["vector"])
            scored.append({
                "turn_number": item["turn_number"],
                "text": item["text"],
                "score": round(float(score), 4),
            })
        scored.sort(key=lambda r: r["score"], reverse=True)
        return scored[:k]

    @staticmethod
    def count_tokens(turns: list[dict]) -> int:
        """Approximate token count using whitespace-separated word counts."""
        return sum(len(str(t.get("text", "")).split()) for t in turns)

    def history_for_prompt(self) -> list[dict]:
        """Return the most recent turns whose total word count fits within max_context_tokens."""
        selected = []
        running_tokens = 0
        for turn in reversed(self.buffer):
            turn_tokens = len(str(turn.get("text", "")).split())
            if selected and running_tokens + turn_tokens > self.max_context_tokens:
                break
            if not selected and turn_tokens > self.max_context_tokens:
                # Truncate single oversized turn so prompt never exceeds cap
                words = str(turn.get("text", "")).split()[: self.max_context_tokens]
                selected.append({"role": turn["role"], "text": " ".join(words)})
                break
            selected.append(turn)
            running_tokens += turn_tokens
        selected.reverse()
        return selected

    def buffer_stats(self) -> dict:
        """Return token counts and whether older turns were dropped from the buffer view."""
        visible = self.history_for_prompt()
        return {
            "total_turns": len(self.buffer),
            "visible_turns": len(visible),
            "dropped_turns": len(self.buffer) - len(visible),
            "visible_tokens": self.count_tokens(visible),
            "total_tokens": self.count_tokens(self.buffer),
            "older_dropped": len(visible) < len(self.buffer),
        }
