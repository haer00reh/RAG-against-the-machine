from chunking.chunk_utils import ChunkUtils
from chunking.md_chunking import MdChunking
from chunking.py_chunking import PyChunking
from ingestion import Ingestion

ing = Ingestion()

ing.collect_paths()
print(ing.md_paths)
print("\n\n\n\n\n\n")
print(ing.py_paths)