import bm25s
from models import MinimalSource
from pathlib import Path
import sys
from ingestion import Ingestion
import json


processed_directory = Path("data/processed")

processed_directory.mkdir(parents=True, exist_ok=True)

class Indexer:

    def __init__(self):
        self.ingestion = Ingestion()
        self.ingestion.collect_paths()
        self.ingestion.chunk_files()

        self.md_corpus = [c.text for c in self.ingestion.md_chunks]
        self.py_corpus = [c.text for c in self.ingestion.py_chunks]
        self.txt_corpus = [c.text for c in self.ingestion.txt_chunks]
        self.md_meta = []
        self.py_meta = []
        self.txt_meta = []
        self.md_tokenized_corpus = []
        self.py_tokenized_corpus = []
        self.txt_tokenized_corpus = []
        self.retriever = bm25s.BM25()

    def init_meta(self):
        self.md_meta = [{
            "file_path": c.file_path,
            "first_character_index": c.first_character_index,
            "last_character_index": c.last_character_index,
        }
        for c in self.ingestion.md_chunks
        ]
        self.py_meta = [{
            "file_path": c.file_path,
            "first_character_index": c.first_character_index,
            "last_character_index": c.last_character_index,
        }
        for c in self.ingestion.py_chunks
        ]
        self.txt_meta = [{
            "file_path": c.file_path,
            "first_character_index": c.first_character_index,
            "last_character_index": c.last_character_index,
        }
        for c in self.ingestion.txt_chunks
        ]


    def index_md(self):
        self.md_tokenized_corpus = bm25s.tokenize(self.md_corpus)
        self.retriever.index(self.md_tokenized_corpus)
        self.retriever.save(str(processed_directory / "bm25_md_index"))
        with open(processed_directory / "md_meta_chunks.json", "w") as f:
            json.dump(self.md_meta, f, indent=4)


    def index_py(self):
        self.py_tokenized_corpus = bm25s.tokenize(self.py_corpus)
        self.retriever.index(self.py_tokenized_corpus)
        self.retriever.save(str(processed_directory / "bm25_py_index"))
        with open(processed_directory / "py_meta_chunks.json", "w") as f:
            json.dump(self.py_meta, f, indent=4)


    def index_txt(self):
        self.txt_tokenized_corpus = bm25s.tokenize(self.txt_corpus)
        self.retriever.index(self.txt_tokenized_corpus)
        self.retriever.save(str(processed_directory / "bm25_txt_index"))
        with open(processed_directory / "txt_meta_chunks.json", "w") as f:
            json.dump(self.txt_meta, f, indent=4)
