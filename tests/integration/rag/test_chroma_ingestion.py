import hashlib
import shutil
from pathlib import Path

from app.rag.ingestion import ingest_policies
from app.rag.vector_store import ChromaPolicyStore


class FakeEmbedder:
    def count_tokens(self, text: str) -> int:
        return max(1, len(text.split()))

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._vector(text) for text in texts]

    @staticmethod
    def _vector(text: str) -> list[float]:
        digest = hashlib.sha256(text.encode()).digest()
        return [((digest[index % len(digest)] / 255.0) * 2) - 1 for index in range(384)]


def _copy_policy_fixture(root: Path) -> None:
    source = Path(__file__).resolve().parents[3] / "task_data" / "policies"
    target = root / "task_data" / "policies"
    target.mkdir(parents=True)
    for file in source.glob("*.md"):
        shutil.copyfile(file, target / file.name)


def test_ingestion_is_repeatable_and_employee_fixture_is_excluded(tmp_path: Path):
    _copy_policy_fixture(tmp_path)
    store = ChromaPolicyStore(tmp_path / "chroma")
    embedder = FakeEmbedder()

    first = ingest_policies(project_root=tmp_path, store=store, embedder=embedder)
    original_count = store.collection.count()
    second = ingest_policies(project_root=tmp_path, store=store, embedder=embedder)

    assert first["documents"] == 5
    assert first["chunks_upserted"] > 0
    assert second["unchanged"] == 5
    assert second["chunks_upserted"] == 0
    assert store.collection.count() == original_count
    assert {chunk.metadata["source_file"] for chunk in store.all_chunks()} == {
        "leave_policy.md",
        "wfh_policy.md",
        "holiday_calendar.md",
        "travel_and_expense_policy.md",
        "benefits_and_workplace_policy.md",
    }

    leave_policy = tmp_path / "task_data" / "policies" / "leave_policy.md"
    leave_policy.write_text(leave_policy.read_text(encoding="utf-8") + "\n## Added Test Section\n\nNew verified rule.\n", encoding="utf-8")
    changed = ingest_policies(project_root=tmp_path, store=store, embedder=embedder)
    assert changed["chunks_upserted"] > 0
    assert store.collection.count() > original_count
