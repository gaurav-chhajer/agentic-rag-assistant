import tempfile
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from app import create_app
from store import VectorStore
from workflow import Claim, Draft, Rewrite, Verdict


class AssistantTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.store = VectorStore(Path(temporary.name) / "test.sqlite3", "fake", self.embed)
        self.claim = Claim(
            text="Claims are due within 30 days.",
            passage_id="policy#1",
            quote="Claims are due within 30 days.",
        )

    @staticmethod
    def embed(texts):
        return [[1.0, 0.0] if "claims" in text.lower() else [0.0, 1.0] for text in texts]

    def client(self, responses):
        responses = iter(responses)

        def structured(schema, instructions, data):
            response = next(responses)
            self.assertIsInstance(response, schema)
            return response

        client = TestClient(create_app(store=self.store, structured=structured))
        self.addCleanup(client.close)
        return client

    def index(self, client):
        response = client.post("/documents", json={"source": "policy", "text": self.claim.quote})
        self.assertEqual(response.status_code, 201)

    def ask(self, client):
        response = client.post("/ask", json={"question": "When are claims due?"})
        self.assertEqual(response.status_code, 200)
        return response.json()

    def test_missing_evidence_and_rejected_claim_trigger_retries(self):
        draft = Draft(claims=[self.claim], missing="")
        client = self.client([
            Draft(claims=[], missing="Need the claims deadline."),
            Rewrite(query="expense claims deadline"),
            draft,
            Verdict(supported=False, reason="Need direct support."),
            Rewrite(query="claims due date"),
            draft,
            Verdict(supported=True, reason="Directly stated."),
        ])
        self.index(client)
        result = self.ask(client)
        self.assertEqual(result["status"], "answered")
        self.assertEqual(result["citations"][0]["quote"], self.claim.quote)
        self.assertEqual([a["outcome"] for a in result["attempts"]], ["retryable", "retryable", "verified"])

    def test_fabricated_quotes_are_rejected_without_calling_the_judge(self):
        bogus = self.claim.model_copy(update={"quote": "Claims are due tomorrow."})
        draft = Draft(claims=[bogus], missing="")
        rewrite = Rewrite(query="claims policy")
        client = self.client([draft, rewrite, draft, rewrite, draft])
        self.index(client)
        result = self.ask(client)
        self.assertEqual(result["status"], "insufficient_evidence")
        self.assertEqual(result["citations"], [])
        self.assertEqual(len(result["attempts"]), 3)

    def test_empty_index_abstains(self):
        client = self.client([Rewrite(query="claims timing"), Rewrite(query="expense deadline")])
        result = self.ask(client)
        self.assertEqual(result["status"], "insufficient_evidence")
        self.assertTrue(all(a["passage_count"] == 0 for a in result["attempts"]))

    def test_reindex_replaces_source_and_vectors_rank_by_similarity(self):
        self.store.ingest("policy", "Claims are due within 30 days.")
        self.store.ingest("other", "Travel requires prior approval.")
        self.assertEqual(self.store.search("claims", 1)[0].source, "policy")
        self.store.ingest("policy", "Revised travel policy.")
        reopened = VectorStore(self.store.path, "fake", self.embed)
        self.assertEqual([p.text for p in reopened.search("claims", 4) if p.source == "policy"],
                         ["Revised travel policy."])
