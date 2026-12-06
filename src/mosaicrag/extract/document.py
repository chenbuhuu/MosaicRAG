"""Query-aware extraction from full documents."""

from __future__ import annotations

import json
from typing import Any

from mosaicrag.generation import ConfiguredGenerator, generate_json
from mosaicrag.prompts import (
    DOCUMENT_INFORMATION_EXTRACTION_PROMPT,
    DOCUMENT_INFORMATION_EXTRACTION_SYSTEM_PROMPT,
)
from mosaicrag.records import ContextRecord, DocTripleRecord, QueryAnalysisRecord, QueryEntityRecord


def _format_query_entities(query_entities: list[QueryEntityRecord]) -> str:
    payload = [
        {
            "text": entity.name,
            "type": entity.entity_type or "unknown",
        }
        for entity in query_entities
        if entity.name
    ]
    return json.dumps(payload, ensure_ascii=False, indent=2)


def _format_query_relations(query_relations: list[str]) -> str:
    payload = [relation for relation in query_relations if str(relation or "").strip()]
    return json.dumps(payload, ensure_ascii=False, indent=2)


def _parse_doc_triples(payload: dict[str, Any], context_id: str, source: str) -> list[DocTripleRecord]:
    raw_triples = payload.get("triples")
    if not isinstance(raw_triples, list):
        raise ValueError(f"Document extraction for {context_id} returned an invalid triples list.")
    doc_triples: list[DocTripleRecord] = []
    for item in raw_triples:
        if not isinstance(item, dict):
            continue
        subject = str(item.get("subject", "") or "").strip()
        predicate = str(item.get("predicate") or item.get("relation") or "").strip()
        obj = str(item.get("object", "") or "").strip()
        if not subject or not predicate or not obj:
            continue
        doc_triples.append(
            DocTripleRecord(
                context_id=context_id,
                subject=subject,
                predicate=predicate,
                object=obj,
                source=source,
            )
        )
    return doc_triples


def extract_doc_triples_for_example(
    *,
    query: str,
    query_analysis: QueryAnalysisRecord,
    contexts: list[ContextRecord],
    document_extractor_llm: ConfiguredGenerator,
) -> list[DocTripleRecord]:
    entities = _format_query_entities(query_analysis.query_entities)
    relations = _format_query_relations(query_analysis.query_relations)
    triples: list[DocTripleRecord] = []
    for context in contexts:
        if not context.raw_document.strip():
            continue
        prompt = DOCUMENT_INFORMATION_EXTRACTION_PROMPT.format(
            query=query,
            query_target=query_analysis.query_target,
            entities=entities,
            relations=relations,
            document=context.raw_document,
        )
        payload = generate_json(
            document_extractor_llm,
            prompt,
            stage=f"Document extraction for {context.id}",
            system_prompt=DOCUMENT_INFORMATION_EXTRACTION_SYSTEM_PROMPT,
        )
        triples.extend(_parse_doc_triples(payload, context.id, context.source))
    return triples
