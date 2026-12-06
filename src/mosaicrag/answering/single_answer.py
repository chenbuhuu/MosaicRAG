"""Single-reference answer helpers for claims and document triples."""

from __future__ import annotations

from concurrent.futures import Executor, Future
import logging
import re
from typing import Any

from mosaicrag.records import (
    ClaimAnswerRecord,
    ClaimRecord,
    ContextRecord,
    DocTripleAnswerRecord,
    DocTripleRecord,
)
from mosaicrag.generation import generate_text
from mosaicrag.prompts import ANSWER_PROMPT

logger = logging.getLogger(__name__)
IDK_PATTERN = re.compile(r"^i\s*(?:do\s*not|don't|dont)\s*know\b", re.IGNORECASE)


def _shorten(text: str, limit: int = 120) -> str:
    stripped = str(text or "").strip().replace("\n", " ")
    if len(stripped) <= limit:
        return stripped
    return stripped[: limit - 3] + "..."


def is_idk_answer(text: str) -> bool:
    stripped = str(text or "").strip()
    if not stripped:
        return False
    normalized = re.sub(r"[\s\"'`.,!?;:()\[\]{}]+$", "", stripped)
    return bool(IDK_PATTERN.match(normalized))


def _build_context_lookup(contexts: list[ContextRecord]) -> dict[str, ContextRecord]:
    return {context.id: context for context in contexts}


def _claim_source(claim: ClaimRecord, context_lookup: dict[str, ContextRecord]) -> str:
    for context_id in claim.context_ids:
        context = context_lookup.get(context_id)
        if context is None:
            continue
        source = str(context.source or "").strip()
        if source:
            return source
    return ""


def _render_doc_triple(doc_triple: DocTripleRecord) -> str:
    return f"{doc_triple.subject} | {doc_triple.predicate} | {doc_triple.object}"


def _generate_claim_answer(
    *,
    query: str,
    query_target: str,
    claim: ClaimRecord,
    context_lookup: dict[str, ContextRecord],
    answer_generator_llm: Any,
) -> ClaimAnswerRecord:
    prompt = ANSWER_PROMPT.format(
        references=claim.claim_text,
        query=query,
        query_target=query_target,
    )
    answer_text = generate_text(answer_generator_llm, prompt).strip()
    source = _claim_source(claim, context_lookup)
    logger.debug(
        "Generated claim answer for %s (source=%s): %s",
        claim.claim_id,
        source or "unknown",
        _shorten(answer_text),
    )
    return ClaimAnswerRecord(
        claim_id=claim.claim_id,
        context_ids=list(claim.context_ids),
        source=source,
        answer_text=answer_text,
        claim_text=claim.claim_text,
    )


def generate_claim_answers(
    *,
    query: str,
    query_target: str,
    claims: list[ClaimRecord],
    contexts: list[ContextRecord],
    answer_generator_llm: Any,
    executor: Executor | None = None,
) -> list[ClaimAnswerRecord]:
    logger.info("Generating answers for %d claims.", len(claims))
    context_lookup = _build_context_lookup(contexts)
    if executor is None:
        return [
            _generate_claim_answer(
                query=query,
                query_target=query_target,
                claim=claim,
                context_lookup=context_lookup,
                answer_generator_llm=answer_generator_llm,
            )
            for claim in claims
        ]
    futures = [
        executor.submit(
            _generate_claim_answer,
            query=query,
            query_target=query_target,
            claim=claim,
            context_lookup=context_lookup,
            answer_generator_llm=answer_generator_llm,
        )
        for claim in claims
    ]
    return [future.result() for future in futures]


def _generate_doc_triple_answer(
    *,
    query: str,
    query_target: str,
    index: int,
    doc_triple: DocTripleRecord,
    answer_generator_llm: Any,
) -> DocTripleAnswerRecord:
    triple_text = _render_doc_triple(doc_triple)
    prompt = ANSWER_PROMPT.format(
        references=triple_text,
        query=query,
        query_target=query_target,
    )
    answer_text = generate_text(answer_generator_llm, prompt).strip()
    doc_triple_id = f"{doc_triple.source}_doc_answer_{index}"
    logger.debug(
        "Generated doc-triple answer for %s (source=%s): %s",
        doc_triple_id,
        doc_triple.source,
        _shorten(answer_text),
    )
    return DocTripleAnswerRecord(
        doc_triple_id=doc_triple_id,
        context_id=doc_triple.context_id,
        source=doc_triple.source,
        answer_text=answer_text,
        triple_text=triple_text,
    )


def submit_doc_triple_answer_jobs(
    *,
    query: str,
    query_target: str,
    doc_triples: list[DocTripleRecord],
    answer_generator_llm: Any,
    executor: Executor,
) -> list[Future[DocTripleAnswerRecord]]:
    logger.info("Generating answers for %d document triples.", len(doc_triples))
    return [
        executor.submit(
            _generate_doc_triple_answer,
            query=query,
            query_target=query_target,
            index=index,
            doc_triple=doc_triple,
            answer_generator_llm=answer_generator_llm,
        )
        for index, doc_triple in enumerate(doc_triples)
    ]


def resolve_doc_triple_answer_jobs(
    futures: list[Future[DocTripleAnswerRecord]],
) -> list[DocTripleAnswerRecord]:
    return [future.result() for future in futures]
