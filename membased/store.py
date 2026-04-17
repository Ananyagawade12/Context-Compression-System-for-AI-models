from memory_types.short_term import ShortTermStore
from memory_types.episodic import EpisodicStore
from memory_types.semantic import SemanticStore
from memory_types.pattern import PatternStore

class MemoryStore:
    def __init__(self):
        self.short_term = ShortTermStore()
        self.episodic = EpisodicStore()
        self.semantic = SemanticStore()
        self.pattern = PatternStore()

    def update(self, user_input: str, extracted: dict):
        # 1. short-term
        self.short_term.update(user_input)

        # 2. semantic
        self.semantic.update(extracted)

        # 3. episodic (basic summary = input for now)
        self.episodic.update(user_input, summary=user_input[:100])

        # 4. pattern
        self.pattern.update(extracted)

    def get_all(self):
        return {
            "short_term": self.short_term.get(),
            "episodic": self.episodic.get(),
            "semantic": self.semantic.get(),
            "pattern": self.pattern.get()
        }