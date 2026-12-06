"""Identify the question target, entities, and relations."""

from __future__ import annotations

from typing import Any

from mosaicrag.generation import ConfiguredGenerator, generate_json
from mosaicrag.prompts import QUERY_ANALYSER_PROMPT
from mosaicrag.records import QueryAnalysisRecord, QueryEntityRecord


def _parse_query_target(payload: dict[str, Any], query: str) -> str:
    query_target = str(payload.get("query_target", "") or "").strip()
    return query_target or query


def _parse_query_entities(payload: dict[str, Any]) -> list[QueryEntityRecord]:
    raw_entities = payload.get("entities", [])
    if isinstance(raw_entities, str):
        raw_entities = [raw_entities]
    if not isinstance(raw_entities, list):
        return []

    query_entities: list[QueryEntityRecord] = []
    for item in raw_entities:
        if isinstance(item, dict):
            name = str(
                item.get("name")
                or item.get("entity")
                or item.get("text")
                or ""
            ).strip()
            entity_type = str(
                item.get("entity_type")
                or item.get("type")
                or item.get("label")
                or ""
            ).strip()
        else:
            name = str(item or "").strip()
            entity_type = ""
        if name:
            query_entities.append(QueryEntityRecord(name=name, entity_type=entity_type))
    return query_entities


def _parse_query_relations(payload: dict[str, Any]) -> list[str]:
    raw_relations = payload.get("relations", [])
    if isinstance(raw_relations, str):
        raw_relations = [raw_relations]
    if not isinstance(raw_relations, list):
        return []

    query_relations: list[str] = []
    for item in raw_relations:
        relation = str(item or "").strip()
        if relation:
            query_relations.append(relation)
    return query_relations


def analyse_query(query: str, *, query_analyser_llm: ConfiguredGenerator) -> QueryAnalysisRecord:
    payload = generate_json(
        query_analyser_llm, QUERY_ANALYSER_PROMPT.format(query=query), stage="Query analysis",
    )
    if not isinstance(payload.get("query_target"), str) or any(
        not isinstance(payload.get(key), (list, str)) for key in ("entities", "relations")
    ):
        raise ValueError("Query analysis returned invalid target, entity, or relation fields.")
    return QueryAnalysisRecord(
        query_target=_parse_query_target(payload, query),
        query_entities=_parse_query_entities(payload),
        query_relations=_parse_query_relations(payload),
    )
