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
        text = Path(path).read_text(encoding="utf-8")
        self.assertIn("Input Tokens: 150", text)
        self.assertIn("Output Tokens: 50", text)
        self.assertIn("$0.003200", text)

    def test_rejection_prevents_reporting(self):
        decision = json.dumps({"approved": False, "score": 0, "feedback": "Rejected" * 20})
        with patch.object(agents.ReviewerAgent, "_mock_response", return_value=decision), \
                patch.object(agents.ReporterAgent, "run") as reporter:
            with self.assertRaises(main.ReviewRejected):
                main.run_workflow("test", use_mock=True)
            reporter.assert_not_called()
        report, = Path("outputs").glob("*.md")
        text = report.read_text(encoding="utf-8")
        self.assertIn("Status: REJECTED", text)
        self.assertIn(decision, text)
        self.assertNotIn("Pass Rate", text)

    def test_invalid_review(self):
        for content in ["not json", "{}", '{"approved":"false","score":90,"feedback":"x"}',
                        '{"approved":true,"score":101,"feedback":"x"}']:
            with self.assertRaises(ValueError):
                agents.ReviewerAgent.approved(content)
        self.assertFalse(agents.ReviewerAgent.approved('{"approved":true,"score":0,"feedback":"bad"}'))

    def test_interrupted_run(self):
        with patch.object(agents.CoderAgent, "run", side_effect=RuntimeError("sensitive detail")):
            with self.assertRaises(RuntimeError):
                main.run_workflow("test", use_mock=True)
        report, = Path("outputs").glob("*.md")
        text = report.read_text(encoding="utf-8")
        self.assertIn("FAILED at CoderAgent", text)
        self.assertIn("## Researcher Agent", text)
        self.assertNotIn("sensitive detail", text)
        self.assertNotIn("## Reporter Agent", text)

    def test_same_second_runs(self):
        with patch("main.datetime") as clock:
            clock.now.return_value.strftime.return_value = "20261214_010203"
            first = main.run_workflow("task one", use_mock=True)
            second = main.run_workflow("task two", use_mock=True)
        self.assertNotEqual(first, second)
        self.assertIn("task one", Path(first).read_text(encoding="utf-8"))
        self.assertIn("task two", Path(second).read_text(encoding="utf-8"))

    def test_pricing(self):
        from metrics import estimate_cost
        result = agents.AgentResult("x", "abc", 1, 1, 3, input_tokens=272000,
                                    output_tokens=100, cached_tokens=1000)
        self.assertAlmostEqual(estimate_cost(result), 2.1724)
        result.input_tokens += 1
        self.assertAlmostEqual(estimate_cost(result), 4.342816)
        result.model = "other"
        self.assertIsNone(estimate_cost(result))

    def test_empty_output_stops_early(self):
        with patch.object(agents.PlannerAgent, "_mock_response", return_value="   "), \
                patch.object(agents.ResearcherAgent, "run") as researcher:
            with self.assertRaises(ValueError):
                main.run_workflow("test", use_mock=True)
            researcher.assert_not_called()

    def test_corrupt_review_stops_pipeline(self):
        with patch.object(agents.ReviewerAgent, "_mock_response", return_value="not JSON"), \
                patch.object(agents.ReporterAgent, "run") as reporter:
            with self.assertRaises(ValueError):
                main.run_workflow("test", use_mock=True)
            reporter.assert_not_called()
        report, = Path("outputs").glob("*.md")
        self.assertIn("FAILED at ReviewerAgent", report.read_text(encoding="utf-8"))
