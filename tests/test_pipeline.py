import asyncio
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

from mosaicrag.config import ApiBackendConfig, PipelineConfig
from mosaicrag.extract import SectionExtractor
from mosaicrag.pipeline import run_pipeline
from mosaicrag.prompts import (
    ANSWER_GENERATOR_SYSTEM_PROMPT,
    BACKCHECKER_SYSTEM_PROMPT,
    DOCUMENT_INFORMATION_EXTRACTION_SYSTEM_PROMPT,
    JUDGER_SYSTEM_PROMPT,
    QUERY_ANALYSER_SYSTEM_PROMPT,
)


class FixedEmbedder:
    def embed_documents(self, texts):
        return [[1.0, 0.0] for _ in texts]


class ModelClient:
    def __init__(self, **kwargs):
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))
        self.options = kwargs
        self.requests = []
        self.request_models = []
        self.closed = False
        self.final_output = "<ANSWER>Lake City</ANSWER>"
        self.verdict = "yes"
        self.invalid_query = None

    def create(self, **kwargs):
        system, user = [message["content"] for message in kwargs["messages"]]
        self.requests.append((system, user))
        self.request_models.append(kwargs["model"])
        if system == QUERY_ANALYSER_SYSTEM_PROMPT:
            result = json.dumps({
                "query_target": "hometown",
                "entities": [{"text": "Sam", "type": "person"}],
                "relations": ["lives in"],
            })
            if self.invalid_query and self.invalid_query in user:
                result = "Unstructured output"
        elif system == DOCUMENT_INFORMATION_EXTRACTION_SYSTEM_PROMPT:
            result = json.dumps({"triples": [{"subject": "Sam", "relation": "lives in", "object": "Lake City"}]})
        elif system == ANSWER_GENERATOR_SYSTEM_PROMPT:
            result = "Lake City"
        elif system == BACKCHECKER_SYSTEM_PROMPT:
            result = self.verdict
        elif system == JUDGER_SYSTEM_PROMPT:
            result = self.final_output
        else:
            raise AssertionError(f"Unexpected prompt role: {system}")
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=result))])

    def close(self):
        self.closed = True


class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.path = Path(self.temporary.name)
        self.client_options = None
        self.clients = []
        self.graph_requests = []
        self.graph_loop_ids = set()
        self.graph_async_client = SimpleNamespace(aclose=AsyncMock())
        self.graph_client = Mock()
        self.section_extractor_factory = Mock(return_value=SectionExtractor(
            SimpleNamespace(build_graph=self.graph), self.graph_client, self.graph_async_client,
        ))
        self.config = PipelineConfig(
            dataset_name="ramdocs",
            data_path=str(self.path / "ramdocs.jsonl"),
            output_dir=str(self.path / "outputs"),
            cache_dir=str(self.path / "cache"),
            api_backend=ApiBackendConfig(
                model_name="test-model", base_url="https://example.invalid/v1", api_key="test-secret",
            ),
            log_level="CRITICAL",
        )
        self.write_samples(["Where does Sam live?"])

        def create_client(**kwargs):
            client = ModelClient(**kwargs)
            if self.client_options is not None:
                self.client_options(client)
            self.clients.append(client)
            return client

        for target, override in (
            ("mosaicrag.pipeline.set_seed", Mock()),
            ("mosaicrag.pipeline.build_spacy_pipeline", Mock(return_value=self.split_sentences)),
            ("mosaicrag.runtime.build_text_embedder", Mock(return_value=FixedEmbedder())),
            ("mosaicrag.runtime.build_section_extractor", self.section_extractor_factory),
            ("mosaicrag.generation.api.require_module", Mock(return_value=SimpleNamespace(OpenAI=create_client))),
        ):
            patcher = patch(target, override)
            patcher.start()
            self.addCleanup(patcher.stop)

    def write_samples(self, queries):
        rows = [
            {
                "id": f"ramdocs_{index}",
                "question": query,
                "documents": [{"text": "Sam lives in Lake City."}],
            }
            for index, query in enumerate(queries)
        ]
        Path(self.config.data_path).write_text(
            "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8",
        )

    def split_sentences(self, text):
        return SimpleNamespace(sents=[SimpleNamespace(text=text)])

    async def graph(self, **kwargs):
        self.graph_requests.append(kwargs)
        self.graph_loop_ids.add(id(asyncio.get_running_loop()))
        return SimpleNamespace(relationships=[SimpleNamespace(
            startEntity=SimpleNamespace(name="Sam", label="person"),
            endEntity=SimpleNamespace(name="Lake City", label="location"),
            name="lives in",
        )])

    def output(self, name):
        return (Path(self.config.output_dir) / name).read_text(encoding="utf-8")

    def test_two_evidence_paths_and_read_only_cache(self):
        self.write_samples(["Where does Sam live?", "What is Sam's hometown?"])
        artifacts = run_pipeline(self.config)
        self.assertEqual(len(artifacts), 2)
        self.assertEqual(len(self.graph_requests), 2)
        self.assertEqual(len(self.graph_loop_ids), 1)
        self.assertEqual(self.graph_requests[0]["sections"], ["Sam lives in Lake City."])
        self.assertEqual(self.graph_requests[0]["max_tries"], 1)
        self.assertEqual(self.clients[0].options["max_retries"], 0)
        self.assertTrue(self.clients[0].closed)
        self.graph_async_client.aclose.assert_awaited_once()
        self.graph_client.close.assert_called_once()
        for record in artifacts:
            self.assertEqual(record.prediction.prediction, "Lake City")
            self.assertEqual(len(record.claim_answers), 1)
            self.assertEqual(len(record.doc_triple_answers), 1)
            self.assertEqual(len(record.final_judge_candidates), 1)
            self.assertEqual(record.final_judge_candidates[0].member_types, ["section-level", "document-level"])
        self.assertEqual({path.name for path in Path(self.config.output_dir).iterdir()}, {
            "artifacts.jsonl", "predictions.jsonl", "config.json",
        })
        self.assertEqual(json.loads(self.output("predictions.jsonl").splitlines()[0]), {
            "example_id": "ramdocs_0",
            "dataset_name": "ramdocs",
            "query": "Where does Sam live?",
            "prediction": "Lake City",
        })
        self.assertNotIn("test-secret", self.output("config.json"))
        first_predictions = self.output("predictions.jsonl")
        (cache,) = Path(self.config.cache_dir).iterdir()
        self.assertEqual({file.name for file in cache.iterdir()}, {
            "ramdocs_triple.json", "ramdocs_doc_triple.json",
        })
        cached_bytes = {file.name: file.read_bytes() for file in cache.iterdir()}

        self.config.cache_read_only = True
        run_pipeline(self.config)
        self.assertEqual(self.output("predictions.jsonl"), first_predictions)
        self.assertEqual(len(self.graph_requests), 2)
        self.assertEqual({file.name: file.read_bytes() for file in cache.iterdir()}, cached_bytes)
        self.assertNotIn(DOCUMENT_INFORMATION_EXTRACTION_SYSTEM_PROMPT, [
            role for role, _ in self.clients[1].requests
        ])

    def test_triple_caches_are_isolated_by_model_and_endpoint(self):
        cache_root = Path(self.config.cache_dir)
        api = self.config.api_backend
        selections = (
            ("vendor/test-model", api.base_url),
            ("vendor-test-model", api.base_url),
            ("vendor/test-model", "https://another-endpoint.invalid/v1"),
        )
        cache_dirs = set()
        for model_name, base_url in selections:
            with self.subTest(model_name=model_name, base_url=base_url):
                api.model_name = model_name
                api.base_url = base_url
                self.config.cache_read_only = True
                with self.assertRaisesRegex(ValueError, "Read-only cache validation failed"):
                    run_pipeline(self.config)

                self.config.cache_read_only = False
                run_pipeline(self.config)
                (new_cache,) = set(cache_root.iterdir()) - cache_dirs
                self.assertEqual({file.name for file in new_cache.iterdir()}, {
                    "ramdocs_triple.json", "ramdocs_doc_triple.json",
                })
                cache_dirs.add(new_cache)

                section_api, _ = self.section_extractor_factory.call_args.args
                self.assertEqual((section_api.model_name, section_api.base_url), (model_name, base_url))
                client = self.clients[-1]
                self.assertEqual(client.options["base_url"], base_url)
                self.assertEqual(set(client.request_models), {model_name})
                self.assertIn(DOCUMENT_INFORMATION_EXTRACTION_SYSTEM_PROMPT, [
                    role for role, _ in client.requests
                ])
        self.assertEqual(len(self.graph_requests), len(selections))
        self.assertEqual(len(self.clients), len(selections))

    def test_answer_without_approved_candidates(self):
        def configure(client):
            client.verdict = "no"
            client.final_output = "<ANSWER>old</ANSWER><ANSWER>Lake City</ANSWER>"

        self.client_options = configure
        (artifact,) = run_pipeline(self.config)
        self.assertEqual(artifact.final_judge_candidates, [])
        self.assertEqual(artifact.prediction.prediction, "Lake City")
        final_prompts = [prompt for role, prompt in self.clients[0].requests if role == JUDGER_SYSTEM_PROMPT]
        self.assertEqual(len(final_prompts), 1)
        self.assertNotIn("[CANDIDATE 1]", final_prompts[0])

    def test_preserves_raw_final_output_without_an_answer_tag(self):
        self.client_options = lambda client: setattr(client, "final_output", "Lake City")
        (artifact,) = run_pipeline(self.config)
        self.assertEqual(artifact.final_raw_output, "Lake City")
        self.assertEqual(artifact.prediction.prediction, "")
        self.assertEqual(sum(role == JUDGER_SYSTEM_PROMPT for role, _ in self.clients[0].requests), 1)

    def test_reports_invalid_stage_output_and_keeps_completed_samples(self):
        self.write_samples(["Where does Sam live?", "Where is the garden?"])
        self.client_options = lambda client: setattr(client, "invalid_query", "Where is the garden?")
        with self.assertRaisesRegex(ValueError, "Query analysis returned no valid JSON"):
            run_pipeline(self.config)
        self.assertTrue(self.clients[0].closed)
        self.assertEqual(len(self.output("predictions.jsonl").splitlines()), 1)
        self.assertEqual(json.loads(self.output("predictions.jsonl"))["prediction"], "Lake City")
        self.assertEqual(len(self.output("artifacts.jsonl").splitlines()), 1)
        self.assertEqual(sum(role == QUERY_ANALYSER_SYSTEM_PROMPT for role, _ in self.clients[0].requests), 2)

    def test_read_only_cache_requires_coverage_before_model_setup(self):
        self.config.cache_read_only = True
        with self.assertRaisesRegex(ValueError, "Read-only cache validation failed"):
            run_pipeline(self.config)
        self.assertEqual(self.clients, [])
        self.assertFalse(Path(self.config.cache_dir).exists())

    def test_section_error_propagates_without_writing_a_cache_entry(self):
        build_graph = AsyncMock(side_effect=RuntimeError("Section extraction failed"))
        extractor = SectionExtractor(
            SimpleNamespace(build_graph=build_graph), self.graph_client, self.graph_async_client,
        )
        with patch("mosaicrag.runtime.build_section_extractor", return_value=extractor):
            with self.assertRaisesRegex(RuntimeError, "Section extraction failed"):
                run_pipeline(self.config)
        build_graph.assert_awaited_once()
        self.assertTrue(self.clients[0].closed)
        self.assertEqual(self.output("predictions.jsonl"), "")
        self.assertEqual(list(Path(self.config.cache_dir).iterdir()), [])


if __name__ == "__main__":
    unittest.main()
