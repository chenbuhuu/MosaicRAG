import unittest
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock, patch

from mosaicrag.generation import ConfiguredGenerator, OpenAIChatBackend, generate_json


class GenerationTests(unittest.TestCase):
    def test_identical_requests_share_one_response_within_a_sample(self):
        started = Event()
        release = Event()

        def send(**kwargs):
            started.set()
            if not release.wait(timeout=2):
                raise RuntimeError("The test did not release the request.")
            return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="answer"))])

        create = Mock(side_effect=send)
        mock_api = SimpleNamespace(OpenAI=Mock(return_value=SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(create=create)),
        )))
        with patch("mosaicrag.generation.api.require_module", return_value=mock_api):
            backend = OpenAIChatBackend("model", "https://example.invalid/v1", "test-key")
        generator = ConfiguredGenerator(backend, {"max_tokens": 32}, "Answer concisely.")
        with ThreadPoolExecutor(max_workers=2) as executor:
            first = executor.submit(generator.generate, "Question")
            try:
                self.assertTrue(started.wait(timeout=2))
                second = executor.submit(generator.generate, "Question")
            finally:
                release.set()
            self.assertEqual(first.result(timeout=2), "answer")
            self.assertEqual(second.result(timeout=2), "answer")
        self.assertEqual(create.call_count, 1)

        backend.reset_request_memoization()
        self.assertEqual(generator.generate("Question"), "answer")
        self.assertEqual(create.call_count, 2)

    def test_structured_output_is_read_from_one_response(self):
        generator = Mock()
        generator.generate.return_value = '\n```json\n{"values": ["{example}"]}\n```\n'
        self.assertEqual(generate_json(generator, "prompt", stage="Example"), {"values": ["{example}"]})
        generator.generate.assert_called_once_with("prompt")


if __name__ == "__main__":
    unittest.main()
