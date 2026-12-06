"""Claim construction helpers."""

from __future__ import annotations

from collections import defaultdict
import logging

from mosaicrag.records import ClaimRecord, SectionTripleRecord

logger = logging.getLogger(__name__)


def _normalize_node(text: str) -> str:
    return str(text or "").strip().lower()


def _is_self_loop(triple: SectionTripleRecord) -> bool:
    return _normalize_node(triple.subject) == _normalize_node(triple.object)


def _path_node_set(triples: list[SectionTripleRecord]) -> set[str]:
    nodes = {_normalize_node(triples[0].subject)}
    for triple in triples:
        nodes.add(_normalize_node(triple.object))
    return nodes


def serialize_triple(triple: SectionTripleRecord) -> str:
    return f"{triple.subject} | {triple.predicate} | {triple.object}"


def _serialize_claim(triples: list[SectionTripleRecord]) -> str:
    return "\n".join(serialize_triple(triple) for triple in triples)


def _is_contiguous_subpath(candidate_path: tuple[str, ...], reference_path: tuple[str, ...]) -> bool:
    if len(candidate_path) >= len(reference_path):
        return False
    window = len(candidate_path)
    return any(reference_path[start : start + window] == candidate_path for start in range(len(reference_path) - window + 1))


def _filter_subsumed_paths(paths: set[tuple[str, ...]]) -> list[tuple[str, ...]]:
    ordered_paths = sorted(paths, key=lambda path: (len(path), path))
    filtered_paths: list[tuple[str, ...]] = []
    for path in ordered_paths:
        if any(_is_contiguous_subpath(path, other_path) for other_path in ordered_paths if path != other_path):
            continue
        filtered_paths.append(path)
    return filtered_paths


def build_claims(triples: list[SectionTripleRecord]) -> list[ClaimRecord]:
    if not triples:
        return []

    filtered_triples = [triple for triple in triples if not _is_self_loop(triple)]
    skipped_triple_count = len(triples) - len(filtered_triples)
    if skipped_triple_count:
        logger.info("Skipped %d self-loop triples before claim construction.", skipped_triple_count)
    if not filtered_triples:
        return []

    claims: list[ClaimRecord] = []
    triples_by_context: dict[str, list[SectionTripleRecord]] = defaultdict(list)
    for triple in filtered_triples:
        triples_by_context[triple.context_id].append(triple)

    for context_id, context_triples in sorted(triples_by_context.items()):
        triple_by_id = {triple.triple_id: triple for triple in context_triples}
        outgoing: dict[str, list[str]] = defaultdict(list)
        for triple in context_triples:
            outgoing[_normalize_node(triple.subject)].append(triple.triple_id)

        seen_paths: set[tuple[str, ...]] = set()
        starting_claim_count = len(claims)

        def _dfs(path_ids: list[str], visited_nodes: set[str]) -> None:
            path_key = tuple(path_ids)
            if path_key in seen_paths:
                return
            seen_paths.add(path_key)

            last_triple = triple_by_id[path_ids[-1]]
            next_ids = outgoing.get(_normalize_node(last_triple.object), [])
            for next_id in next_ids:
                if next_id in path_ids:
                    continue
                next_triple = triple_by_id[next_id]
                next_object = _normalize_node(next_triple.object)
                if next_object in visited_nodes:
                    continue
                _dfs(path_ids + [next_id], visited_nodes | {next_object})

        for triple in context_triples:
            _dfs(
                [triple.triple_id],
                _path_node_set([triple]),
            )

        filtered_paths = _filter_subsumed_paths(seen_paths)
        for path_ids in filtered_paths:
            path_triples = [triple_by_id[triple_id] for triple_id in path_ids]
            claims.append(
                ClaimRecord(
                    claim_id=f"claim_{len(claims)}",
                    triple_ids=list(path_ids),
                    context_ids=[context_id],
                    claim_text=_serialize_claim(path_triples),
                    hop_count=len(path_ids),
                )
            )
        logger.info(
            "Built %d claims for context %s from %d raw paths and %d triples.",
            len(claims) - starting_claim_count,
            context_id,
            len(seen_paths),
            len(context_triples),
        )

    logger.info(
        "Built %d claims across %d contexts.",
        len(claims),
        len(triples_by_context),
    )
    return claims
