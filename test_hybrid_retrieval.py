
from pathlib import Path

from app.rag.chunker import load_policy_chunks
from app.rag.retriever import BM25Retriever, HybridRetriever
from app.rag.vector_store import PolicyVectorStore


# 1. Load existing HR policy documents
policies_dir = Path("data/policies")
chunks = load_policy_chunks(policies_dir)

print(f"\nTotal policy chunks: {len(chunks)}")


# 2. Initialize BM25
bm25 = BM25Retriever(chunks)


# 3. Connect to the existing ChromaDB collection
vector_store = PolicyVectorStore(
    persist_directory="data/chroma_db",
    collection_name="hr_policy_chunks",
)

print(f"ChromaDB stored chunks: {vector_store.count()}")


if vector_store.count() == 0:
    raise RuntimeError(
        "ChromaDB is empty. Run the application to synchronize policy chunks first."
    )


# 4. Initialize Hybrid Retriever
hybrid = HybridRetriever(
    bm25_retriever=bm25,
    vector_store=vector_store,
)


# 5. Test questions
questions = [
    "How many annual leave days are available?",
    "Can unused sick leave be carried forward?",
    "What happens if I take more than two days of sick leave?",
    "What is the work from home policy?",
]


for question in questions:

    print("\n" + "=" * 80)
    print("QUESTION:", question)

    # BM25 results
    print("\n--- BM25 RESULTS ---")

    bm25_results = bm25.search(question, top_k=4)

    for rank, (chunk, score) in enumerate(bm25_results, start=1):
        print(f"\nRank: {rank}")
        print(f"Score: {score:.4f}")
        print(f"Chunk: {chunk.chunk_id}")
        print(f"Section: {chunk.section}")
        print(f"Text: {chunk.text[:250]}")


    # ChromaDB results
    print("\n--- CHROMADB RESULTS ---")

    vector_results = vector_store.search(question, top_k=4)

    for rank, result in enumerate(vector_results, start=1):
        print(f"\nRank: {rank}")
        print(f"Distance: {result['distance']:.4f}")
        print(f"Chunk: {result['id']}")
        print(f"Text: {result['text'][:250]}")


    # Hybrid results
    print("\n--- HYBRID RESULTS ---")

    hybrid_results = hybrid.search(question, top_k=4)

    for rank, (chunk, score) in enumerate(hybrid_results, start=1):
        print(f"\nRank: {rank}")
        print(f"RRF Score: {score:.6f}")
        print(f"Chunk: {chunk.chunk_id}")
        print(f"Section: {chunk.section}")
        print(f"Text: {chunk.text[:250]}")
