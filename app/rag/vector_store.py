from pathlib import Path
import chromadb
from sentence_transformers import SentenceTransformer

class PolicyVectorStore:
    def __init__(self, persist_directory: str='data/chroma_db', collection_name: str='hr_policies', embedding_model: str='BAAI/bge-small-en-v1.5'):
        self.persist_directory = Path(persist_directory)
        self.persist_directory.mkdir(parents=True, exist_ok=True)
        self.embedding_model = SentenceTransformer(embedding_model)
        self.client = chromadb.PersistentClient(path=str(self.persist_directory))
        self.collection = self.client.get_or_create_collection(name=collection_name, metadata={'hnsw:space': 'cosine'})

    def add_documents(self, chunks: list[dict]) -> None:
        if not chunks:
            return
        ids = [str(chunk['id']) for chunk in chunks]
        documents = [chunk['text'] for chunk in chunks]
        metadatas = [chunk.get('metadata', {}) for chunk in chunks]
        embeddings = self.embedding_model.encode(documents, normalize_embeddings=True).tolist()
        self.collection.upsert(ids=ids, documents=documents, metadatas=metadatas, embeddings=embeddings)

    def search(self, query: str, top_k: int=4) -> list[dict]:
        query_embedding = self.embedding_model.encode(query, normalize_embeddings=True).tolist()
        results = self.collection.query(query_embeddings=[query_embedding], n_results=min(top_k, self.collection.count()))
        matches = []
        if not results['ids']:
            return matches
        for i, document_id in enumerate(results['ids'][0]):
            matches.append({'id': document_id, 'text': results['documents'][0][i], 'metadata': results['metadatas'][0][i], 'distance': results['distances'][0][i]})
        return matches

    def count(self) -> int:
        return self.collection.count()

    def add_policy_chunks(self, chunks) -> None:
        '''Store existing HR policy Chunk objects in ChromaDB.'''

        if not chunks:
            return
        ids = [chunk.chunk_id for chunk in chunks]
        documents = [chunk.index_text for chunk in chunks]
        metadatas = [{'source_file': chunk.source_file, 'doc_id': chunk.doc_id, 'doc_title': chunk.doc_title, 'section': chunk.section} for chunk in chunks]
        embeddings = self.embedding_model.encode(documents, normalize_embeddings=True).tolist()
        self.collection.upsert(ids=ids, documents=documents, metadatas=metadatas, embeddings=embeddings)

    def sync_policy_chunks(self, chunks) -> None:
        '''Synchronize ChromaDB with the current HR policy chunks.'''

        if not chunks:
            raise ValueError('No policy chunks found. Skipping ChromaDB synchronization.')
        existing_ids = set(self.collection.get()['ids'])
        current_ids = {chunk.chunk_id for chunk in chunks}
        stale_ids = existing_ids - current_ids
        if stale_ids:
            self.collection.delete(ids=list(stale_ids))
        self.add_policy_chunks(chunks)
        print(f'ChromaDB synchronization completed. Added/updated: {len(current_ids)}, Removed: {len(stale_ids)}, Total: {self.collection.count()}')


