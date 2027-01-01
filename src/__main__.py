from ingestion import Ingestion
from index import Indexer


indexer = Indexer()

indexer.init_meta()
indexer.index_md()