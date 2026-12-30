from ingestion import Ingestion

ing = Ingestion()

ing.collect_paths()
ing.chunk_files()
mds = ing.md_chunks
pys = ing.py_chunks
md_keys = list(mds.keys())
py_keys = list(pys.keys())
print(py_keys)