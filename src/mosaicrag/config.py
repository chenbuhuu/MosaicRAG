"""Configuration for a MosaicRAG run."""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Mapping

from mosaicrag.dependencies import require_module


@dataclass(slots=True)
class GenerationConfig:
    max_tokens: int
    stop_words: list[str] = field(default_factory=list)


@dataclass(slots=True)
class StageConfig:
    generation: GenerationConfig


@dataclass(slots=True)
class ApiBackendConfig:
    model_name: str = ""
    base_url: str = ""
    api_key: str = field(default="", repr=False)
    api_key_file: str = ""
    temperature: float = 0.0
    top_p: float | None = None
    enable_thinking: bool = False


@dataclass(slots=True)
class RelationExtractionConfig:
    embedding_model: str = "BAAI/bge-base-en-v1.5"
    embedding_device: str = ""
    ent_threshold: float = 0.8
    rel_threshold: float = 0.7


@dataclass(slots=True)
class RecallConfig:
    entity_recall_p: float = 0.3
    relation_recall_p: float = 0.3
    recall_temperature: float = 1.0


@dataclass(slots=True)
class RuntimeConfig:
    max_concurrency: int = 8
    enable_request_memoization: bool = True


@dataclass(slots=True)
class PipelineConfig:
    dataset_name: str = ""
    data_path: str = ""
    output_dir: str = ""
    dataset_split: str = ""
    case_num: int = -1
    top_k: int = -1
    seed: int = 42
    spacy_model: str = "en_core_web_lg"
    max_sent_len: int = 512
    cache_dir: str = "cache"
    cache_read_only: bool = False
    log_level: str = "INFO"
    env_file: str = ""
    api_backend: ApiBackendConfig = field(default_factory=ApiBackendConfig)
    relation_extraction: RelationExtractionConfig = field(default_factory=RelationExtractionConfig)
    query_analyser: StageConfig = field(default_factory=lambda: StageConfig(GenerationConfig(512)))
    judger: StageConfig = field(default_factory=lambda: StageConfig(GenerationConfig(4096)))
    answer_generator: StageConfig = field(default_factory=lambda: StageConfig(GenerationConfig(4096)))
    backchecker: StageConfig = field(default_factory=lambda: StageConfig(GenerationConfig(128)))
    recall: RecallConfig = field(default_factory=RecallConfig)
    runtime: RuntimeConfig = field(default_factory=RuntimeConfig)


def _parse_value(value: str, default: Any) -> Any:
    if isinstance(default, bool):
        normalized = value.strip().lower()
        if normalized in {"true", "1", "yes", "y", "on"}:
            return True
        if normalized in {"false", "0", "no", "n", "off"}:
            return False
        raise ValueError("expected a boolean")
    if not value:
        return default
    if default is None:
        return float(value) if value.strip().lower() not in {"", "none", "null"} else None
    return type(default)(value)


def load_runtime_config(
    env_file: str = "",
    overrides: Mapping[str, Any] | None = None,
) -> PipelineConfig:
    """Read a file and process environment, then apply explicit CLI values."""
    path = Path(env_file or ".env").expanduser()
    values: dict[str, str | None] = {}
    if path.is_file():
        values.update(require_module("dotenv").dotenv_values(path))
    elif env_file:
        raise ValueError(f"Configuration file does not exist: {path}")
    values.update(os.environ)
    overrides = overrides or {}

    def read(name: str, default: Any) -> Any:
        value = overrides.get(name)
        if value is None:
            value = values.get(name.upper())
        if value is None:
            return default
        try:
            return _parse_value(str(value), default)
        except ValueError as exc:
            raise ValueError(f"Invalid value for {name.upper()}: {exc}") from None

    config = PipelineConfig(env_file=str(path) if path.is_file() else "")
    for name in (
        "dataset_name", "data_path", "output_dir", "dataset_split", "case_num", "top_k",
        "seed", "spacy_model", "max_sent_len", "cache_dir", "cache_read_only", "log_level",
    ):
        setattr(config, name, read(name, getattr(config, name)))

    api = config.api_backend
    for name in ("model_name", "base_url", "api_key", "api_key_file", "temperature", "top_p", "enable_thinking"):
        option = name if name.startswith("api_") else f"api_{name}"
        setattr(api, name, read(option, getattr(api, name)))
    if overrides.get("api_key") is not None:
        if overrides.get("api_key_file") is not None:
            raise ValueError("Pass one of --api_key and --api_key_file.")
        api.api_key_file = ""

    extraction = config.relation_extraction
    for name in ("embedding_model", "embedding_device", "ent_threshold", "rel_threshold"):
        setattr(extraction, name, read(name, getattr(extraction, name)))
    extraction.embedding_device = extraction.embedding_device.strip()

    for name in ("query_analyser", "judger", "answer_generator", "backchecker"):
        generation = getattr(config, name).generation
        generation.max_tokens = read(f"{name}_max_tokens", generation.max_tokens)

    for name in ("entity_recall_p", "relation_recall_p", "recall_temperature"):
        setattr(config.recall, name, read(name, getattr(config.recall, name)))
    for name in ("max_concurrency", "enable_request_memoization"):
        setattr(config.runtime, name, read(name, getattr(config.runtime, name)))
    return config


def validate_runtime_config(config: PipelineConfig) -> PipelineConfig:
    api = config.api_backend
    if api.api_key_file:
        try:
            key = Path(api.api_key_file).expanduser().read_text(encoding="utf-8-sig").strip()
        except (OSError, UnicodeError):
            raise ValueError(f"Cannot read API key file: {api.api_key_file}") from None
        if not key or any(char.isspace() for char in key):
            raise ValueError("API key file must contain one nonempty key on a single line.")
        api.api_key = key

    required = {
        "dataset_name": config.dataset_name,
        "data_path": config.data_path,
        "output_dir": config.output_dir,
        "cache_dir": config.cache_dir,
        "api_model_name": api.model_name,
        "api_base_url": api.base_url,
        "api_key": api.api_key,
        "embedding_model": config.relation_extraction.embedding_model,
    }
    missing = [name for name, value in required.items() if not value.strip()]
    if missing:
        raise ValueError(f"Required configuration: {', '.join(missing)}.")
    if config.recall.recall_temperature <= 0:
        raise ValueError("RECALL_TEMPERATURE must be positive.")
    if config.runtime.max_concurrency < 1:
        raise ValueError("MAX_CONCURRENCY must be at least 1.")
    return config


def config_to_dict(config: PipelineConfig) -> dict[str, Any]:
    payload = asdict(config)
    del payload["api_backend"]["api_key"]
    return payload
