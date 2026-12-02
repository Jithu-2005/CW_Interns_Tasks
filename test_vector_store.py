
from app.rag.vector_store import PolicyVectorStore

store = PolicyVectorStore()

chunks = [
    {
        "id": "policy_001",
        "text": "Employees are entitled to 12 days of annual leave per year.",
        "metadata": {"source": "leave_policy.md"},
    },
    {
        "id": "policy_002",
        "text": "Employees must submit a medical certificate for sick leave exceeding two days.",
        "metadata": {"source": "sick_leave_policy.md"},
    },
]

store.add_documents(chunks)

print("Total stored chunks:", store.count())

results = store.search(
    "How many vacation days can employees take?",
    top_k=2,
)

for result in results:
    print("\nRetrieved:", result["text"])
    print("Source:", result["metadata"])
