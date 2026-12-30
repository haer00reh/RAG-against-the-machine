from chunk_utils import ChunkUtils
from pathlib import Path

data_directory = Path("../data/raw/vllm-0.10.1/")
prefixes = (".md", ".py", ".pyi", ".txt")

class Ingestion:

    def __init__(self):
        self.chunk_utils = ChunkUtils()
        self.file_paths = []
        self.txt_chunks = {}
        self.md_chunks = {}
        self.py_chunks = {}

    def collect_paths(self):
        for item in data_directory.rglob("*"):
            if item.is_file() and item.suffix in prefixes:
                self.file_paths.append(item)

    def chunk_files(self):
        for file_path in self.file_paths:
            with open(file_path, "r") as f:
                raw_text = f.read()
            if file_path.suffix == ".md":
                self.md_chunks[file_path] = self.chunk_utils.chunk_file(
                    str(file_path), raw_text
                )
            elif file_path.suffix in (".py", ".pyi"):
                self.py_chunks[file_path] = self.chunk_utils.chunk_file(
                    str(file_path), raw_text
                )
            else:
                self.txt_chunks[file_path] = self.chunk_utils.chunk_file(
                    str(file_path), raw_text
                )