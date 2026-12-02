"""Guards the Task 1 review finding "no tool docstrings": the build fails if any tool or public method
of the agent's service / flow / repository classes is missing a docstring."""
import ast
import importlib.util
import inspect
import unittest
from pathlib import Path

from app.agent.leave_flow import LeaveFlow
from app.agent.orchestrator import Orchestrator
from app.agent.planner import Planner
from app.domain import rules
from app.domain.employees import EmployeeDirectory
from app.domain.leave_service import LeaveService
from app.llm.client import GroqLLM
from app.rag.answerer import PolicyAnswerer
from app.rag.retriever import BM25Retriever, ChromaRetriever, QwenEmbedder
from app.storage.db import Database
from app.storage.leave_repo import LeaveRepository
from app.storage.session_repo import SessionRepository
from ui.api_client import ApiClient

# Every function exposed to the agent as a tool. These need full Args/Returns sections.
TOOLS = {
    "rag.answer": PolicyAnswerer.answer,
    "get_balances": LeaveService.get_balances,
    "validate_leave": LeaveService.validate,
    "submit_leave": LeaveService.submit,
    "get_request": LeaveService.get_request,
    "list_requests": LeaveService.list_requests,
}

# Classes whose PUBLIC methods must all have at least a one-line docstring.
DOCUMENTED_CLASSES = [LeaveService, PolicyAnswerer, Planner, LeaveFlow, Orchestrator, GroqLLM,
                      SessionRepository, LeaveRepository, EmployeeDirectory, BM25Retriever,
                      ChromaRetriever, QwenEmbedder, Database, ApiClient]


class DocstringTests(unittest.TestCase):
    def test_every_tool_has_a_complete_docstring(self):
        for name, fn in TOOLS.items():
            doc = inspect.getdoc(fn) or ""
            with self.subTest(tool=name):
                self.assertTrue(doc, f"tool {name} has no docstring")
                self.assertIn(f"Tool `{name}`", doc, f"{name}: first line should name the tool")
                self.assertIn("Args:", doc, f"{name}: document the arguments")
                self.assertIn("Returns:", doc, f"{name}: document the return value")
                self.assertIn("Raises:", doc, f"{name}: document the errors")
                self.assertIn("Side effects:", doc, f"{name}: say whether it reads or writes data")

    def test_public_methods_and_classes_have_docstrings(self):
        for cls in DOCUMENTED_CLASSES:
            with self.subTest(cls=cls.__name__):
                self.assertTrue(inspect.getdoc(cls), f"{cls.__name__} has no class docstring")
            for name, member in inspect.getmembers(cls, inspect.isfunction):
                if name.startswith("_"):
                    continue
                with self.subTest(method=f"{cls.__name__}.{name}"):
                    self.assertTrue(inspect.getdoc(member), f"{cls.__name__}.{name} has no docstring")

    def test_every_module_class_and_function_has_a_docstring(self):
        """Scans the source, so a new tool or helper cannot be added without a docstring."""
        root = Path(__file__).resolve().parent.parent
        files = [f for folder in ("app", "ui", "scripts") for f in (root / folder).rglob("*.py")]
        self.assertGreater(len(files), 20)
        missing = []
        for path in files:
            source = path.read_text(encoding="utf-8")
            if not source.strip():
                continue  # empty __init__.py
            tree = ast.parse(source)
            for node in ast.walk(tree):
                if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                    if not ast.get_docstring(node):
                        missing.append(f"{path.relative_to(root)}:{getattr(node, 'name', '<module>')}")
        self.assertEqual(sorted(missing), [])

    def test_business_rule_entrypoint_is_documented(self):
        self.assertIn("Returns:", inspect.getdoc(rules.validate) or "")

    @unittest.skipUnless(importlib.util.find_spec("fastapi"), "fastapi not installed")
    def test_api_handlers_have_docstrings(self):
        from app.api import routes
        for name, fn in inspect.getmembers(routes, inspect.isfunction):
            if fn.__module__ == routes.__name__:
                with self.subTest(handler=name):
                    self.assertTrue(inspect.getdoc(fn), f"route handler {name} has no docstring")
