"""Section triple extraction with iText2KG Star."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import Any, Awaitable, Callable

from mosaicrag.config import ApiBackendConfig
from mosaicrag.dependencies import require_module
from mosaicrag.generation.parameters import build_model_extra_body
from mosaicrag.records import ContextRecord, SectionTripleRecord


def _getattr_path(obj: Any, path: list[str], default: Any = "") -> Any:
    current = obj
    for key in path:
        current = getattr(current, key, None)
        if current is None:
            return default
    return current


def flatten_relationships_for_context(
    context: ContextRecord,
    relationships: list[Any],
) -> list[SectionTripleRecord]:
    triple_records: list[SectionTripleRecord] = []
    for index, relationship in enumerate(relationships):
        triple_records.append(
            SectionTripleRecord(
                triple_id=f"{context.id}_triple_{index}",
                context_id=context.id,
                source=context.source,
                timestamp=context.timestamp,
                subject=str(_getattr_path(relationship, ["startEntity", "name"], "")),
                subject_type=str(_getattr_path(relationship, ["startEntity", "label"], "")),
                predicate=str(getattr(relationship, "name", "")),
                object=str(_getattr_path(relationship, ["endEntity", "name"], "")),
                object_type=str(_getattr_path(relationship, ["endEntity", "label"], "")),
                observation_timestamps=list(
                    _getattr_path(relationship, ["properties", "observation_dates"], []) or []
                ),
            )
        )
    return triple_records


@dataclass(slots=True)
class SectionPromptParser:
    model: Any
    calculate_embeddings: Callable[[str | list[str]], Awaitable[Any]]

    async def extract_information_as_json_for_context(
        self, output_data_structure: Any, contexts: list[str], system_query: str,
    ) -> list[Any]:
        prompts = [f"# Context: {context}\n\n# Question: {system_query}\n\nAnswer: " for context in contexts]
        return await self.model.with_structured_output(output_data_structure).abatch(prompts)


@dataclass(slots=True)
class SectionExtractor:
    graph_builder: Any
    http_client: Any
    http_async_client: Any

    async def close(self) -> None:
        try:
            await self.http_async_client.aclose()
        finally:
            self.http_client.close()

    async def extract(
        self, context: ContextRecord, *, ent_threshold: float, rel_threshold: float,
    ) -> list[SectionTripleRecord]:
        sections = [sentence for sentence in context.sentences if sentence.strip()]
        if not sections:
            return []
        graph = await self.graph_builder.build_graph(
            sections=sections,
            observation_date=context.timestamp,
            ent_threshold=ent_threshold,
            rel_threshold=rel_threshold,
            max_tries=1,
        )
        return flatten_relationships_for_context(context, graph.relationships)


def build_section_extractor(config: ApiBackendConfig, embedder: Any) -> SectionExtractor:
    itext2kg = require_module("itext2kg")
    langchain_openai = require_module("langchain_openai")
    openai = require_module("openai")
    client = openai.DefaultHttpxClient()
    async_client = openai.DefaultAsyncHttpxClient()
    llm = langchain_openai.ChatOpenAI(
        model=config.model_name,
        temperature=config.temperature,
        openai_api_key=config.api_key,
        openai_api_base=config.base_url,
        max_retries=0,
        http_client=client,
        http_async_client=async_client,
        extra_body=build_model_extra_body(
            config.model_name, enable_thinking=config.enable_thinking, base_url=config.base_url,
        ) or None,
    )
    builder = itext2kg.iText2KG_Star(llm_model=llm, embeddings_model=embedder)
    relation_stage = builder.simple_irelations_extractor
    relation_stage.langchain_output_parser = SectionPromptParser(
        llm, relation_stage.langchain_output_parser.calculate_embeddings,
    )
    return SectionExtractor(builder, client, async_client)


async def extract_section_triples(
    contexts: list[ContextRecord],
    extractor: SectionExtractor,
    *,
    ent_threshold: float,
    rel_threshold: float,
) -> list[SectionTripleRecord]:
    semaphore = asyncio.Semaphore(4)

    async def extract_context(context: ContextRecord) -> list[SectionTripleRecord]:
        async with semaphore:
            return await extractor.extract(context, ent_threshold=ent_threshold, rel_threshold=rel_threshold)

    tasks = [asyncio.create_task(extract_context(context)) for context in contexts]
    try:
        grouped = await asyncio.gather(*tasks)
    finally:
        for task in tasks:
            if not task.done():
                task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
    return [triple for triples in grouped for triple in triples]
