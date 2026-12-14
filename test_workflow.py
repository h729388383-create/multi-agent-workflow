import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import httpx
from openai import OpenAI

import agents
import main


class WorkflowTests(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.addCleanup(os.chdir, os.getcwd())
        os.chdir(work.name)
        quiet = patch.object(main.console, "print")
        quiet.start()
        self.addCleanup(quiet.stop)

    def test_models(self):
        for name in [None, "6.2A", "gpt-6.2-astra", "GPT-6.2-Astra", "6.3A"]:
            with self.subTest(name=name):
                self.assertEqual(agents.resolve_model(name), "gpt-6.3-astra")
        self.assertEqual(agents.resolve_model("other-model"), "other-model")
        self.assertEqual(agents.CoderAgent(use_mock=True).model, "gpt-6.3-astra")

    def test_cli_default_and_legacy(self):
        for args in [[], ["--model", "gpt-6.2-astra"]]:
            with patch.object(sys, "argv", ["main.py", "--mock", *args]), \
                    patch("main.OpenAI") as factory:
                main.main()
                factory.assert_not_called()
                report, = Path("outputs").glob("*.md")
                self.assertEqual(report.read_text(encoding="utf-8").count("- Model: gpt-6.3-astra"), 5)
                report.unlink()

    def test_sdk_requests_without_network(self):
        requests = []

        def respond(request):
            body = json.loads(request.content)
            requests.append(body)
            content = "sample output" * 6
            if body.get("response_format"):
                content = json.dumps({"approved": True, "score": 96, "feedback": "ok"})
            return httpx.Response(200, json={
                "id": "local", "object": "chat.completion", "created": 1,
                "model": "gpt-6.3-astra-snapshot",
                "choices": [{"index": 0, "finish_reason": "stop",
                             "message": {"role": "assistant", "content": content}}],
                "usage": {"prompt_tokens": 30, "completion_tokens": 10, "total_tokens": 40},
            })

        client = OpenAI(api_key="test", http_client=httpx.Client(transport=httpx.MockTransport(respond)))
        with patch("main.OpenAI", return_value=client) as factory:
            path = main.run_workflow("test", "GPT-6.2-Astra")
            factory.assert_called_once()
        self.assertTrue(client.is_closed())
        self.assertEqual([r["model"] for r in requests], ["gpt-6.3-astra"] * 5)
        self.assertFalse(any("temperature" in r for r in requests))
        self.assertEqual(Path(path).read_text(encoding="utf-8").count("- Model: gpt-6.3-astra-snapshot"), 5)
