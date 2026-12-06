"""Model clients, embeddings, and execution resources for one run."""

from __future__ import annotations

import asyncio
import random
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from typing import Any

from mosaicrag.cache import TripleCacheStore
from mosaicrag.config import PipelineConfig, StageConfig
from mosaicrag.dependencies import require_module
from mosaicrag.extract import SectionExtractor, build_section_extractor, extract_section_triples
from mosaicrag.generation import ConfiguredGenerator, OpenAIChatBackend
from mosaicrag.prompts import (
    ANSWER_GENERATOR_SYSTEM_PROMPT,
    BACKCHECKER_SYSTEM_PROMPT,
    JUDGER_SYSTEM_PROMPT,
    QUERY_ANALYSER_SYSTEM_PROMPT,
)
from mosaicrag.recall import build_text_embedder
from mosaicrag.records import ContextRecord, SectionTripleRecord


@dataclass(slots=True)
class RuntimeResources:
    config: PipelineConfig
    api_backend: OpenAIChatBackend
    embedder: Any
    cache: TripleCacheStore
    executor: ThreadPoolExecutor
    query_analyser: ConfiguredGenerator
    answer_generator: ConfiguredGenerator
    backchecker: ConfiguredGenerator
    judger: ConfiguredGenerator
    _section_loop: asyncio.AbstractEventLoop | None = field(default=None, init=False, repr=False)
    _section_extractor: SectionExtractor | None = field(default=None, init=False, repr=False)

    def extract_sections(self, contexts: list[ContextRecord]) -> list[SectionTripleRecord]:
        if self._section_loop is None:
            self._section_loop = asyncio.new_event_loop()
        if self._section_extractor is None:
            self._section_extractor = build_section_extractor(self.config.api_backend, self.embedder)
        thresholds = self.config.relation_extraction
        return self._section_loop.run_until_complete(
            extract_section_triples(
                contexts,
                self._section_extractor,
                ent_threshold=thresholds.ent_threshold,
                rel_threshold=thresholds.rel_threshold,
            )
        )

    def close(self) -> None:
        try:
            self.executor.shutdown(wait=True, cancel_futures=True)
        finally:
            try:
                if self._section_loop is not None:
                    try:
                        if self._section_extractor is not None:
                            self._section_loop.run_until_complete(self._section_extractor.close())
                    finally:
                        self._section_loop.close()
            finally:
                self.api_backend.close()


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch = require_module("torch")
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_runtime(config: PipelineConfig, cache: TripleCacheStore) -> RuntimeResources:
    extraction = config.relation_extraction
    embedder = build_text_embedder(extraction.embedding_model, device=extraction.embedding_device)
    api = config.api_backend
    backend = OpenAIChatBackend(
        model_name=api.model_name,
        base_url=api.base_url,
        api_key=api.api_key,
        temperature=api.temperature,
        top_p=api.top_p,
        enable_thinking=api.enable_thinking,
        enable_request_memoization=config.runtime.enable_request_memoization,
    )

    def generator(stage: StageConfig, system_prompt: str) -> ConfiguredGenerator:
        return ConfiguredGenerator(backend, asdict(stage.generation), system_prompt)

    return RuntimeResources(
        config=config,
        api_backend=backend,
        embedder=embedder,
        cache=cache,
        executor=ThreadPoolExecutor(
            max_workers=config.runtime.max_concurrency,
            thread_name_prefix="mosaicrag",
        ),
        query_analyser=generator(config.query_analyser, QUERY_ANALYSER_SYSTEM_PROMPT),
        answer_generator=generator(config.answer_generator, ANSWER_GENERATOR_SYSTEM_PROMPT),
        backchecker=generator(config.backchecker, BACKCHECKER_SYSTEM_PROMPT),
        judger=generator(config.judger, JUDGER_SYSTEM_PROMPT),
    )
