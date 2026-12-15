import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import httpx
from fastapi.testclient import TestClient
from openai import OpenAI

from app import create_app


class ProviderAdapterTests(unittest.TestCase):
    def test_groq_structured_response_contract_with_local_retrieval(self):
        calls = []
        quote = "Expense claims are due within 30 days."

        def handle(request):
            payload = json.loads(request.content)
            endpoint = request.url.path
            calls.append(endpoint)
            self.assertEqual(request.url.host, "api.groq.com")
            self.assertEqual(endpoint, "/openai/v1/responses")
            self.assertNotIn("store", payload)
            schema = payload["text"]["format"]["name"]
            if schema == "Draft":
                result = {
                    "claims": [{"text": quote, "passage_id": "policy#1", "quote": quote}],
                    "missing": "",
                }
            else:
                self.assertEqual(schema, "Verdict")
                result = {"supported": True, "reason": "The source states the deadline."}
            return httpx.Response(200, json={
                "id": "resp_test", "object": "response", "status": "completed",
                "output": [{
                    "id": "msg_test", "type": "message", "role": "assistant",
                    "status": "completed", "content": [{
                        "type": "output_text", "text": json.dumps(result), "annotations": [],
                    }],
                }],
            })

        with tempfile.TemporaryDirectory() as directory, httpx.Client(
            transport=httpx.MockTransport(handle)
        ) as transport:
            provider = OpenAI(
                api_key="test-key", base_url="https://api.groq.com/openai/v1",
                http_client=transport,
            )
            with patch.dict(os.environ, {
                "GROQ_API_KEY": "test-key",
                "RAG_DB_PATH": str(Path(directory) / "test.sqlite3"),
            }), patch("app.OpenAI", return_value=provider) as constructor, TestClient(create_app()) as client:
                self.assertEqual(client.get("/health").json(), {"status": "ready"})
                ingest = client.post("/documents", json={"source": "policy", "text": quote})
                self.assertEqual(ingest.status_code, 201)
                answer = client.post("/ask", json={"question": "When are expense claims due?"})
                self.assertEqual(answer.status_code, 200)
                self.assertEqual(answer.json()["status"], "answered")
                self.assertEqual(answer.json()["citations"][0]["quote"], quote)
                self.assertEqual(constructor.call_args.kwargs["api_key"], "test-key")
                self.assertEqual(constructor.call_args.kwargs["base_url"], "https://api.groq.com/openai/v1")

        self.assertEqual(calls, ["/openai/v1/responses", "/openai/v1/responses"])
