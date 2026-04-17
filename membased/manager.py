   

from extractor import MemoryExtractor
from store import MemoryStore

from retriever import MemoryRetriever

class MemoryManager:
    def __init__(self, llm_call, embed_fn):
        self.extractor = MemoryExtractor(llm_call)
        self.store = MemoryStore()
        self.retriever = MemoryRetriever(embed_fn)

    def process_input(self, user_input: str):
        extracted = self.extractor.extract(user_input)
        self.store.update(user_input, extracted)

    def get_context(self, query: str):
        memory = self.store.get_all()
        return self.retriever.retrieve(query, memory)