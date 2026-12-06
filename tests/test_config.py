import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from mosaicrag.config import config_to_dict, load_runtime_config, validate_runtime_config


class ConfigTests(unittest.TestCase):
    def test_file_environment_and_explicit_options(self):
        with tempfile.TemporaryDirectory() as root:
            env_file = Path(root) / "run.env"
            env_file.write_text("QUERY_ANALYSER_MAX_TOKENS=201\nMAX_CONCURRENCY=3\n", encoding="utf-8")
            with patch.dict(os.environ, {"MAX_CONCURRENCY": "6", "CACHE_READ_ONLY": "true"}, clear=True):
                config = load_runtime_config(str(env_file), {"max_concurrency": 7})
            self.assertEqual(config.query_analyser.generation.max_tokens, 201)
            self.assertEqual(config.runtime.max_concurrency, 7)
            self.assertTrue(config.cache_read_only)

    def test_key_file_is_used_and_config_is_safe_to_serialize(self):
        with tempfile.TemporaryDirectory() as root:
            key_file = Path(root) / "key.txt"
            key_file.write_text("fixture-key\n", encoding="utf-8-sig")
            env_file = Path(root) / "run.env"
            env_file.touch()
            with patch.dict(os.environ, {}, clear=True):
                config = load_runtime_config(str(env_file), {
                    "api_key_file": str(key_file),
                    "dataset_name": "ramdocs",
                    "data_path": "questions.jsonl",
                    "output_dir": "outputs",
                    "api_model_name": "test-model",
                    "api_base_url": "https://example.invalid/v1",
                })
            validate_runtime_config(config)
            self.assertEqual(config.api_backend.api_key, "fixture-key")
            self.assertNotIn("api_key", config_to_dict(config)["api_backend"])


if __name__ == "__main__":
    unittest.main()
