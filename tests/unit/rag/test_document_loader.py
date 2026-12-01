from app.rag.document_loader import POLICY_FILES, load_policy_documents


def test_loader_reads_exact_policy_allowlist_and_metadata():
    docs = load_policy_documents()

    assert {doc.source_file for doc in docs} == POLICY_FILES
    assert len(docs) == 5
    assert all(doc.document_id and doc.document_version and doc.effective_date for doc in docs)
    assert all(doc.effective_date == "2026-01-01" for doc in docs)
    assert all("employees.json" not in doc.source_file for doc in docs)
