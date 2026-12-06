"""Triple recall helpers."""

from __future__ import annotations

import logging
import math
from typing import Any

from mosaicrag.records import QueryAnalysisRecord, SectionTripleRecord
from mosaicrag.dependencies import MissingDependencyError, require_module

logger = logging.getLogger(__name__)


def _cosine_similarity(left: list[float], right: list[float]) -> float:
    if not left or not right or len(left) != len(right):
        return 0.0
    numerator = sum(a * b for a, b in zip(left, right))
    left_norm = math.sqrt(sum(a * a for a in left))
    right_norm = math.sqrt(sum(b * b for b in right))
    if left_norm == 0.0 or right_norm == 0.0:
        return 0.0
    return numerator / (left_norm * right_norm)


def _softmax(scores: list[float], temperature: float) -> list[float]:
    if not scores:
        return []
    if temperature <= 0.0:
        raise ValueError("recall temperature must be positive.")
    scaled_scores = [score / temperature for score in scores]
    max_score = max(scaled_scores)
    exp_scores = [math.exp(score - max_score) for score in scaled_scores]
    total = sum(exp_scores)
    if total == 0.0:
        return [0.0 for _ in exp_scores]
    return [score / total for score in exp_scores]


def nucleus_sample_ids(
    scored_items: list[tuple[str, float]],
    p: float,
    *,
    temperature: float = 1.0,
) -> list[str]:
    if not scored_items:
        return []
    probabilities = _softmax([score for _, score in scored_items], temperature)
    ranked = sorted(
        [(item_id, score, prob) for (item_id, score), prob in zip(scored_items, probabilities)],
        key=lambda item: item[1],
        reverse=True,
    )
    selected_ids: list[str] = []
    cumulative = 0.0
    threshold = min(max(p, 0.0), 1.0)
    for item_id, _, probability in ranked:
        selected_ids.append(item_id)
        cumulative += probability
        if cumulative >= threshold:
            break
    return selected_ids or [ranked[0][0]]


def build_text_embedder(model_name: str, *, device: str = ""):
    if not model_name:
        raise MissingDependencyError("A recall embedding model is required for triple recall.")
    langchain_community = require_module(
        "langchain_community.embeddings",
        install_hint="`langchain_community` is required for recall embeddings.",
    )
    embedder_kwargs: dict[str, Any] = {"model_name": model_name}
    normalized_device = str(device or "").strip()
    if normalized_device:
        embedder_kwargs["model_kwargs"] = {"device": normalized_device}
    return langchain_community.HuggingFaceEmbeddings(**embedder_kwargs)


def _embed_texts(embedder: Any, texts: list[str]) -> list[list[float]]:
    if not texts:
        return []
    return list(embedder.embed_documents(texts))


def _embed_texts_cached(
    embedder: Any,
    texts: list[str],
    batch_cache: dict[tuple[str, ...], list[list[float]]],
) -> list[list[float]]:
    if not texts:
        return []
    cache_key = tuple(texts)
    embeddings = batch_cache.get(cache_key)
    if embeddings is None:
        embeddings = _embed_texts(embedder, texts)
        batch_cache[cache_key] = embeddings
    return embeddings


def _serialize_triple(triple: SectionTripleRecord) -> str:
    return " ".join(
        part.strip()
        for part in [triple.subject, triple.predicate, triple.object]
        if str(part or "").strip()
    )


def _score_text_route(
    query_texts: list[str],
    candidate_texts: list[str],
    item_ids: list[str],
    embedder: Any,
    batch_cache: dict[tuple[str, ...], list[list[float]]] | None = None,
) -> list[tuple[str, float]]:
    if not query_texts or not candidate_texts or not item_ids:
        return []

    if batch_cache is None:
        query_embeddings = _embed_texts(embedder, query_texts)
        candidate_embeddings = _embed_texts(embedder, candidate_texts)
    else:
        query_embeddings = _embed_texts_cached(embedder, query_texts, batch_cache)
        candidate_embeddings = _embed_texts_cached(embedder, candidate_texts, batch_cache)
    if not query_embeddings or not candidate_embeddings:
        return []

    scored_items: list[tuple[str, float]] = []
    for item_id, candidate_embedding in zip(item_ids, candidate_embeddings):
        item_score = 0.0
        for query_embedding in query_embeddings:
            item_score = max(item_score, _cosine_similarity(query_embedding, candidate_embedding))
        scored_items.append((item_id, item_score))
    return scored_items


def _preview_scored_items(scored_items: list[tuple[str, float]], limit: int = 3) -> list[tuple[str, float]]:
    ranked = sorted(scored_items, key=lambda item: item[1], reverse=True)
    return [(item_id, round(score, 4)) for item_id, score in ranked[:limit]]


def recall_triple_ids(
    query_analysis: QueryAnalysisRecord,
    triples: list[SectionTripleRecord],
    embedder: Any,
    *,
    query: str = "",
    entity_recall_p: float,
    relation_recall_p: float,
    recall_temperature: float,
) -> list[str]:
    if not triples:
        logger.info("Triple recall skipped because there are no triples.")
        return []
    logger.info(
        "Running triple recall over %d triples with target=%r entities=%d relations=%d",
        len(triples),
        query_analysis.query_target,
        len(query_analysis.query_entities),
        len(query_analysis.query_relations),
    )

    triple_ids = [triple.triple_id for triple in triples]
    triple_subjects = [triple.subject for triple in triples]
    triple_objects = [triple.object for triple in triples]
    triple_predicates = [triple.predicate for triple in triples]
    triple_texts = [_serialize_triple(triple) for triple in triples]
    embedding_batch_cache: dict[tuple[str, ...], list[list[float]]] = {}

    entity_scored_items: list[tuple[str, float]] = []
    if query_analysis.query_entities:
        query_entity_texts = [entity.name for entity in query_analysis.query_entities if entity.name]
        query_entity_embeddings = _embed_texts_cached(
            embedder,
            query_entity_texts,
            embedding_batch_cache,
        )
        triple_subject_embeddings = _embed_texts_cached(
            embedder,
            triple_subjects,
            embedding_batch_cache,
        )
        triple_object_embeddings = _embed_texts_cached(
            embedder,
            triple_objects,
            embedding_batch_cache,
        )
        for index, triple_id in enumerate(triple_ids):
            triple_score = 0.0
            for query_embedding in query_entity_embeddings:
                triple_score = max(
                    triple_score,
                    _cosine_similarity(query_embedding, triple_subject_embeddings[index]),
                    _cosine_similarity(query_embedding, triple_object_embeddings[index]),
                )
            entity_scored_items.append((triple_id, triple_score))
    else:
        logger.info("Entity recall route skipped because query_entities is empty.")

    relation_scored_items = _score_text_route(
        [item for item in query_analysis.query_relations if item],
        triple_predicates,
        triple_ids,
        embedder,
        embedding_batch_cache,
    )
    query_target_scored_items = _score_text_route(
        [query_analysis.query_target] if query_analysis.query_target else [],
        triple_texts,
        triple_ids,
        embedder,
        embedding_batch_cache,
    )
    query_scored_items = _score_text_route(
        [query] if query else [],
        triple_texts,
        triple_ids,
        embedder,
        embedding_batch_cache,
    )

    entity_selected_ids = nucleus_sample_ids(
        entity_scored_items,
        entity_recall_p,
        temperature=recall_temperature,
    )
    relation_selected_ids = nucleus_sample_ids(
        relation_scored_items,
        relation_recall_p,
        temperature=recall_temperature,
    )
    query_target_selected_ids = nucleus_sample_ids(
        query_target_scored_items,
        relation_recall_p,
        temperature=recall_temperature,
    )
    query_selected_ids = nucleus_sample_ids(
        query_scored_items,
        relation_recall_p,
        temperature=recall_temperature,
    )

    logger.info(
        "Recall route summary: entity=%d relation=%d query_target=%d query=%d",
        len(entity_selected_ids),
        len(relation_selected_ids),
        len(query_target_selected_ids),
        len(query_selected_ids),
    )
    logger.debug(
        "Recall route top scores: entity=%s relation=%s query_target=%s query=%s",
        _preview_scored_items(entity_scored_items),
        _preview_scored_items(relation_scored_items),
        _preview_scored_items(query_target_scored_items),
        _preview_scored_items(query_scored_items),
    )

    selected_ids: list[str] = []
    seen_ids: set[str] = set()
    for route_ids in (
        entity_selected_ids,
        relation_selected_ids,
        query_target_selected_ids,
        query_selected_ids,
    ):
        for triple_id in route_ids:
            if triple_id in seen_ids:
                continue
            seen_ids.add(triple_id)
            selected_ids.append(triple_id)
    if selected_ids:
        logger.info("Triple recall selected %d unique triples.", len(selected_ids))
        logger.debug("Recalled triple ids: %s", selected_ids)
    return selected_ids
