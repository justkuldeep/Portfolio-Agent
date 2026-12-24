import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from fastapi.testclient import TestClient

with patch.dict(os.environ, GEMINI_API_KEY="test"):
    from app import main


class StreamingTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.object(main, "ensure_index"))
        self.enterContext(patch.object(main.rag, "retrieve", return_value=[
            {"id": "nova", "title": "Nova", "text": "Nova is an assistant."}
        ]))
        self.models = self.enterContext(patch.object(main.gemini, "_client")).return_value.models
        self.client = self.enterContext(TestClient(main.app))

    def ask(self):
        return self.client.post("/ask", json={"question": "Who is Nova?"},
                                headers={"Accept": "text/event-stream"})

    def test_stream(self):
        self.models.generate_content_stream.return_value = [
            SimpleNamespace(text=t) for t in [None, "Nova", " is\nhere!"]
        ]
        response = self.ask()
        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.headers["content-type"].startswith("text/event-stream"))
        self.assertEqual(response.text, (
            'event: status\ndata: {"stage": "searching"}\n\n'
            'event: status\ndata: {"stage": "preparing"}\n\n'
            'event: delta\ndata: {"text": "Nova"}\n\n'
            'event: delta\ndata: {"text": " is\\nhere!"}\n\n'
            'event: done\ndata: {"sources": [{"id": "nova", "title": "Nova"}]}\n\n'
        ))

    def test_failed_search_does_not_report_preparing(self):
        main.rag.retrieve.side_effect = RuntimeError("private detail")
        with self.assertLogs(main.log, level="ERROR"):
            body = self.ask().text
        self.assertIn("searching", body)
        self.assertNotIn("preparing", body)
        self.assertNotIn("private detail", body)
        self.assertIn("event: error", body)

    def test_error_after_partial_answer(self):
        def broken():
            yield SimpleNamespace(text="Partial")
            raise RuntimeError("private detail")

        self.models.generate_content_stream.return_value = broken()
        with self.assertLogs(main.log, level="ERROR"):
            body = self.ask().text
        self.assertIn("event: error", body)
        self.assertNotIn("private detail", body)
        self.assertNotIn("event: done", body)

    def test_json_by_default(self):
        self.models.generate_content.return_value.text = "Answer"
        response = self.client.post("/ask", json={"question": "Who is Nova?"})
        self.assertEqual(response.json(), {
            "answer": "Answer", "sources": [{"id": "nova", "title": "Nova"}]
        })
