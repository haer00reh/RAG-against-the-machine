from ingestion import Ingestion
from index import Indexer
from retrieval import Retriever

indexer = Indexer()
indexer.init_meta()
indexer.index_md()
indexer.index_py()
indexer.index_txt()
retriever = Retriever()