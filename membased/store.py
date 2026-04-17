import time
from schema import MemorySystem

def normalize_text(text: str) -> str:
    return " ".join(str(text).lower().strip().split())

class MemoryStore:
    MAX_SHORT_TERM = 7

    def __init__(self):
        self.memory = MemorySystem()

    def get_all(self) -> dict:
        return {
            "semantic": {
                "facts": list(self.memory.semantic.facts),
                "constraints": list(self.memory.semantic.constraints),
            },
            "episodic": list(self.memory.episodic.events),
            "pattern": list(self.memory.pattern.patterns),
            "short_term": list(self.memory.short_term.recent_turns),
        }

    def _build_event_summary(self, extracted: dict) -> str:
        parts = []
        for key in ["facts", "tasks", "constraints"]:
            items = extracted.get(key, [])
            if items:
                normalized_items = [normalize_text(i) for i in items if i]
                if normalized_items:
                    parts.append(f"{key}: " + "; ".join(normalized_items))
        return " | ".join(parts).strip()

    def _is_duplicate_event(self, summary: str) -> bool:
        if not summary:
            return False
        normalized_summary = normalize_text(summary)
        for event in self.memory.episodic.events:
            if normalize_text(event.get("summary", "")) == normalized_summary:
                return True
        return False

    def update(self, user_input: str, extracted: dict):
        normalized_input = normalize_text(user_input)
        if normalized_input:
            self._update_short_term(normalized_input)

        self._update_episodic(normalized_input, extracted)
        self._update_semantic(extracted)
        self._update_pattern(normalized_input, extracted)  # Add this line

    def _update_pattern(self, normalized_input: str, extracted: dict):
        # Example: detect simple patterns like repeated keywords
        keywords = normalized_input.split()
        for kw in keywords:
            if kw not in self.memory.pattern.patterns:
                self.memory.pattern.patterns.append(kw)

    def _update_short_term(self, normalized_input: str):
        if not self.memory.short_term.recent_turns or self.memory.short_term.recent_turns[-1] != normalized_input:
            self.memory.short_term.recent_turns.append(normalized_input)
        self.memory.short_term.recent_turns = self.memory.short_term.recent_turns[-self.MAX_SHORT_TERM :]

    def _update_episodic(self, normalized_input: str, extracted: dict):
        summary = self._build_event_summary(extracted)
        if summary and not self._is_duplicate_event(summary):
            self.memory.episodic.events.append({
                "input": normalized_input,
                "summary": summary,
                "timestamp": time.time()
            })

    def _update_semantic(self, extracted: dict):
        for fact in extracted.get("facts", []):
            normalized_fact = normalize_text(fact)
            if normalized_fact and normalized_fact not in self.memory.semantic.facts:
                self.memory.semantic.facts.append(normalized_fact)

        for constraint in extracted.get("constraints", []):
            normalized_constraint = normalize_text(constraint)
            if normalized_constraint and normalized_constraint not in self.memory.semantic.constraints:
                self.memory.semantic.constraints.append(normalized_constraint)