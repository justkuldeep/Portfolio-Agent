import unittest
from unittest.mock import Mock, patch

from app import rag
from app.chunker import load_chunks
from app.config import BASE_DIR


class ProjectPriorityTests(unittest.TestCase):
    def setUp(self):
        chunks = load_chunks(BASE_DIR / "data" / "kuldeep_portfolio_knowledge_base_v2.md")

        def rows(ids, include=None):
            # Chroma can return documents in a different order from the requested IDs.
            selected = [c for c in reversed(chunks) if c.id in ids]
            return {"documents": [c.text for c in selected],
                    "metadatas": [c.metadata for c in selected]}

        self.collection = Mock()
        self.collection.get.side_effect = rows
        old = rows(["project_ghumo_india", "project_csv_visualizer", "project_muse",
                    "project_nova_overview", "projects_overview"])
        self.collection.query.return_value = {
            **{key: [value] for key, value in old.items()}, "distances": [[0.1] * 5]
        }
        self.enterContext(patch.object(rag.gemini, "embed", return_value=[[0.1]]))

    def test_order(self):
        ai = ["project_youtube_rag_overview", "project_nova_overview"]
        web = ["project_scibble", "project_muse"]
        for question, expected in [
            ("What are Kuldeep's strongest projects?", list(rag.LATEST)),
            ("Explain me his 5 projects", list(rag.FEATURED)),
            ("Walk me through five of his best projects", list(rag.FEATURED)),
            ("His latest work?", list(rag.LATEST)),
            ("Explain 3 recent projects", list(rag.LATEST[:3])),
            ("List all projects", list(rag.LATEST) + ["projects_overview"]),
            ("Best AIML projects?", ai),
            ("AI/ML projects", ai),
            ("Which machine learning apps has he built?", ai),
            ("full-stack projects", web),
            ("What about web development?", web),
            ("What fullstack applications has he built?", web),
            ("AI and web projects", ai + web),
        ]:
            with self.subTest(question=question):
                results = rag.retrieve(self.collection, question, [], k=5)
                ids = [row["id"] for row in results]
                self.assertEqual(ids[:len(expected)], expected)
                self.assertEqual(len(set(ids)), len(ids))

    def test_specific_questions_keep_semantic_search(self):
        for question in ["Tell me about Ghumo India", "CSV Visualizer project",
                         "Which projects involve Docker?", "AI/ML internship availability",
                         "Which embedding model does the YouTube RAG project use?"]:
            self.assertEqual(rag.select_projects(question, []).ids, ())

    def test_topic_switch(self):
        previous = [{"role": "user", "content": "AI projects?"}]
        self.assertEqual(rag.select_projects("What about full stack?", previous).ids, rag.WEB_PROJECTS)
        self.assertEqual(rag.select_projects("List those projects", previous).ids, rag.AI_PROJECTS)

    def test_recruiter_facts(self):
        self.assertEqual(rag.select_projects("Does he know Docker?", []).ids, ("skills_frameworks_tools",))
        for question in ["Where is his résumé PDF?", "Share his CV", "Download resume"]:
            passages = rag.retrieve(self.collection, question, [], k=2)
            self.assertEqual([p["id"] for p in passages], ["faq_resume", "resume_status"])
            for p in passages:
                self.assertIn("https://kuldeep-soni.vercel.app/assets/resume/Kuldeep_Soni_Resume.pdf", p["text"])
        nova = rag.retrieve(self.collection, "Which project achieved 0.95 MRR?", [], k=1)[0]
        self.assertIn("Nova scored 0.95 MRR", nova["text"])
        video = rag.retrieve(self.collection, "YouTube RAG MRR?", [], k=1)[0]
        self.assertEqual(video["id"], "project_youtube_rag_data_eval")
        self.assertNotIn("0.95", video["text"])

    def test_recruiter_answers_match_in_json_and_stream(self):
        import json
        import os
        from fastapi.testclient import TestClient
        with patch.dict(os.environ, GEMINI_API_KEY="test"):
            from app import main
        self.enterContext(patch.object(main, "ensure_index", return_value=self.collection))
        client = self.enterContext(TestClient(main.app))
        payload = {"question": "Explain me his 5 projects", "history": [
            {"role": "user", "content": "What is Ghumo India?"},
            {"role": "assistant", "content": "Ghumo India is a travel project."},
        ]}
        response = client.post("/ask", json=payload).json()
        lines = response["answer"].split("\n\n")
        names = ["Scibble", "Muse", "Portfolio with Nova", "YouTube RAG Agent", "SAISA"]
        self.assertEqual(len(lines), 5)
        for i, name in enumerate(names, 1):
            self.assertTrue(lines[i-1].startswith(f"{i}. {name}"))
        self.assertNotIn("Ghumo India", response["answer"])
        self.assertNotIn("CSV Visualizer", response["answer"])
        self.assertEqual([s["id"] for s in response["sources"]], list(rag.FEATURED))
        stream = client.post("/ask", json=payload, headers={"Accept": "text/event-stream"})
        events = [json.loads(line[6:]) for line in stream.text.splitlines() if line.startswith("data: ")]
        self.assertEqual([e["stage"] for e in events[:2]], ["searching", "preparing"])
        self.assertEqual("".join(e["text"] for e in events[2:-1]), response["answer"])
        self.assertEqual(events[-1]["sources"], response["sources"])
        self.collection.query.assert_not_called()
        rag.gemini.embed.assert_not_called()
