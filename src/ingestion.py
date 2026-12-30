from chunking.chunk_utils import ChunkUtils
from chunking.md_chunking import MdChunking
from chunking.py_chunking import PyChunking
from pathlib import Path

data_directory = Path("../data/raw/vllm-0.10.1/")
prefixes = (".md", ".py", ".pyi", ".txt")

class Ingestion:

    def __init__(self):
        self.chunk_utils = ChunkUtils()
        self.md_chunking = MdChunking()
        self.py_chunking = PyChunking()
        self.md_paths = []
        self.py_paths = []

    def collect_paths(self):
        for item in data_directory.rglob("*"):
            if item.is_file() and item.suffix in prefixes:
                if item.suffix == ".md":
                    self.md_paths.append(item)
                elif item.suffix in (".py", ".pyi"):
                    self.py_paths.append(item)
