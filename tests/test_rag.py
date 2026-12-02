import tempfile
import unittest
from unittest import mock

from app.config import Settings
from app.rag.answerer import PolicyAnswerer
from app.rag.chunker import load_policy_chunks
from app.rag.retriever import BM25Retriever, ChromaRetriever
from tests.helpers import NOT_FOUND, ScriptedLLM, answer


class RetrievalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.settings = Settings()
        cls.chunks = load_policy_chunks(cls.settings.policies_dir)
        cls.retriever = BM25Retriever(cls.chunks)

    def test_all_five_documents_are_indexed_with_metadata(self):
        self.assertEqual({c.source for c in self.chunks}, {
            "leave_policy.md", "wfh_policy.md", "holiday_calendar.md",
            "travel_and_expense_policy.md", "benefits_and_workplace_policy.md"})
        self.assertTrue(all(c.doc_id and c.heading is not None for c in self.chunks))

    def test_questions_route_to_the_right_document(self):
        cases = {
            "What is the sick leave carry-forward rule?": "leave_policy.md",
            "Can I work from abroad?": "wfh_policy.md",
            "What are the December holidays?": "holiday_calendar.md",
            "What is the hotel limit per night in Mumbai?": "travel_and_expense_policy.md",
            "How much is the L&D allowance?": "benefits_and_workplace_policy.md",
        }
        for q, source in cases.items():
            top = self.retriever.search(q, 3)
            self.assertIn(source, [h.chunk.source for h in top], q)

    def test_unrelated_query_has_no_hits(self):
        self.assertEqual(self.retriever.search("xyzzy plugh", 4), [])


class AnswererTests(unittest.TestCase):
    def setUp(self):
        self.settings = Settings()
        self.retriever = BM25Retriever(load_policy_chunks(self.settings.policies_dir))

    def make(self, llm):
        return PolicyAnswerer(self.retriever, llm, self.settings)

    def test_grounded_answer_carries_a_citation(self):
        llm = ScriptedLLM(answers=[answer("Sick leave cannot be carried forward.", ["c1"])])
        res = self.make(llm).answer("What is the sick leave carry-forward rule?")
        self.assertTrue(res.answerable)
        self.assertTrue(res.citations and "leave_policy.md" in res.citations[0])

    def test_model_refusal_is_respected(self):
        res = self.make(ScriptedLLM(answers=[NOT_FOUND])).answer("What is the dress code?")
        self.assertFalse(res.answerable)

    def test_no_relevant_chunks_refuses_without_calling_llm(self):
        llm = ScriptedLLM()
        res = self.make(llm).answer("What is the CEO's salary?")  # best BM25 score is below the floor
        self.assertFalse(res.answerable)
        self.assertEqual(llm.calls, [])

    def test_invented_source_ids_fall_back_to_a_real_citation(self):
        llm = ScriptedLLM(answers=[answer("Up to 14 calendar days per year.", ["c99", "zzz"])])
        res = self.make(llm).answer("Can I work from abroad?")
        self.assertTrue(res.citations and "wfh_policy.md" in res.citations[0])

    def test_answerable_true_with_empty_text_is_treated_as_refusal(self):
        res = self.make(ScriptedLLM(answers=[answer("   ")])).answer("Can I work from abroad?")
        self.assertFalse(res.answerable)

    def test_rag_scores_are_recorded(self):
        calls = []
        with mock.patch("app.rag.answerer.observability.score_span", lambda name, val, **kw: calls.append((name, val))):
            self.make(ScriptedLLM(answers=[answer("Sick leave cannot be carried forward.", ["c1"])])).answer(
                "What is the sick leave carry-forward rule?"
            )
            self.make(ScriptedLLM()).answer("What is the CEO's salary?")
        self.assertIn(("rag_answerable", 1), calls)
        self.assertIn(("rag_citation_valid", 1), calls)
        self.assertIn(("rag_answerable", 0), calls)
        self.assertIn(("rag_top_score", 0.0), calls)


class _FakeEmbedder:
    """Deterministic unit-test embedder mapping key policy terms onto orthogonal axes."""

    _AXES = ("sick", "abroad", "holiday", "hotel", "allowance", "salary")

    def __init__(self):
        self.doc_calls = 0

    def _vec(self, text: str) -> list[float]:
        low = text.lower()
        v = [1.0 if kw in low else 0.0 for kw in self._AXES] + [0.1]
        norm = sum(x * x for x in v) ** 0.5
        return [x / norm for x in v]

    def encode_documents(self, texts: list[str]) -> list[list[float]]:
        self.doc_calls += 1
        return [self._vec(t) for t in texts]

    def encode_query(self, query: str) -> list[float]:
        return self._vec(query)


class ChromaRetrieverTests(unittest.TestCase):
    def test_chroma_retriever_indexes_searches_persists_and_refuses(self):
        chunks = load_policy_chunks(Settings().policies_dir)
        embedder = _FakeEmbedder()
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            retriever = ChromaRetriever(chunks, persist_dir=tmp, embedder=embedder, min_score=0.50)
            self.assertEqual(embedder.doc_calls, 1)
            hits = retriever.search("sick leave carry forward", top_k=2)
            self.assertTrue(hits and hits[0].chunk.source == "leave_policy.md")
            self.assertGreaterEqual(hits[0].score, 0.50)

            # Reopening with unchanged chunks skips re-embedding completely
            embedder2 = _FakeEmbedder()
            retriever2 = ChromaRetriever(chunks, persist_dir=tmp, embedder=embedder2, min_score=0.50)
            self.assertEqual(embedder2.doc_calls, 0)
            self.assertTrue(retriever2.search("abroad", top_k=1)[0].chunk.source == "wfh_policy.md")

            # Out-of-KB query scores below Chroma min_score and refuses without calling LLM
            llm = ScriptedLLM()
            ans = PolicyAnswerer(retriever2, llm, Settings()).answer("What is the CEO's salary?")
            self.assertFalse(ans.answerable)
            self.assertEqual(llm.calls, [])


if __name__ == "__main__":
    unittest.main()
