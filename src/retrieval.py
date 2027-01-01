import bm25s
import json
from index import processed_directory

class Retriever:
    def __init__(self):
        self.loaded = bm25s.BM25.load(str(processed_directory / "bm25_md_index"))
        with open(processed_directory / "md_meta_chunks.json", "r", encoding="utf-8") as f:
            self.loaded_meta = json.load(f)

    def retrieve(self, query, k=3):
        tokenized_query = bm25s.tokenize([query])[0]
        scores = self.loaded.get_scores(tokenized_query)
        top_k_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]
        return [self.loaded_meta[i] for i in top_k_indices]