"""Command-line interface for MosaicRAG."""

import argparse

from mosaicrag.config import load_runtime_config, validate_runtime_config
from mosaicrag.pipeline import run_pipeline


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run MosaicRAG on a multi-document QA dataset.")
    parser.add_argument("--env_file", default="", help="Path to an environment configuration file.")
    parser.add_argument("--dataset_name", help="RAMDocs, Conflicts, or AmbigDocs.")
    parser.add_argument("--data_path", help="Path to the input dataset.")
    parser.add_argument("--output_dir", help="Directory for predictions and run records.")
    parser.add_argument("--cache_dir", help="Root directory for model-specific section and document triple caches.")
    parser.add_argument("--cache_read_only", help="Require complete triple caches for the selected model (true/false).")
    parser.add_argument("--max_concurrency", type=int, help="Parallel answer and verification requests within a sample.")
    parser.add_argument("--enable_request_memoization", help="Reuse identical requests within a sample (true/false).")
    for name in (
        "dataset_split", "log_level", "spacy_model", "api_model_name", "api_base_url",
        "api_key", "api_key_file", "api_enable_thinking", "embedding_model", "embedding_device",
    ):
        parser.add_argument(f"--{name}")
    for name in (
        "case_num", "top_k", "seed", "max_sent_len", "query_analyser_max_tokens",
        "judger_max_tokens", "answer_generator_max_tokens", "backchecker_max_tokens",
    ):
        parser.add_argument(f"--{name}", type=int)
    for name in (
        "api_temperature", "api_top_p", "ent_threshold", "rel_threshold",
        "entity_recall_p", "relation_recall_p", "recall_temperature",
    ):
        parser.add_argument(f"--{name}", type=float)
    return parser


def main() -> None:
    parser = build_parser()
    options = vars(parser.parse_args())
    env_file = options.pop("env_file")
    try:
        config = validate_runtime_config(load_runtime_config(env_file, options))
    except ValueError as exc:
        parser.error(str(exc))
    run_pipeline(config)
