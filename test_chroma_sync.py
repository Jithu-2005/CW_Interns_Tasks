from app.config import get_settings
from app.rag.chunker import load_policy_chunks
from app.rag.vector_store import PolicyVectorStore

settings = get_settings()

chunks = load_policy_chunks(settings.policies_dir)
print(f"Policy chunks loaded: {len(chunks)}")

vector_store = PolicyVectorStore(
    persist_directory=settings.chroma_persist_directory,
    collection_name=settings.chroma_collection_name,
    embedding_model=settings.embedding_model,
)

vector_store.sync_policy_chunks(chunks)

print(f"ChromaDB stored chunks: {vector_store.count()}")