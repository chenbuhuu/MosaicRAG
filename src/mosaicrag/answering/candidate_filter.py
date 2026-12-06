"""Candidate deduplication and document-grounded backcheck helpers."""

from __future__ import annotations

from concurrent.futures import Executor
import logging
import re
import unicodedata
from typing import Any

from mosaicrag.answering.single_answer import is_idk_answer
from mosaicrag.records import (
    CandidateBackcheckRecord,
    ClaimAnswerRecord,
    ContextRecord,
    DocumentCandidateRecord,
    DocTripleAnswerRecord,
)
from mosaicrag.generation import generate_text
from mosaicrag.prompts import BACKCHECK_PROMPT

logger = logging.getLogger(__name__)

VERDICT_PATTERN = re.compile(r"\b(yes|no)\b", re.IGNORECASE)
TRAILING_PUNCTUATION = ".,;:!?"


def _normalize_candidate_answer(text: str) -> str:
    normalized = unicodedata.normalize("NFKC", str(text or ""))
    normalized = normalized.strip().casefold()
    normalized = normalized.strip("\"'`")
    normalized = re.sub(r"\s+", " ", normalized)
    normalized = normalized.rstrip(TRAILING_PUNCTUATION).rstrip()
    return normalized


def _shorten(text: str, limit: int = 120) -> str:
    stripped = str(text or "").strip().replace("\n", " ")
    if len(stripped) <= limit:
        return stripped
    return stripped[: limit - 3] + "..."


def _build_context_lookup(contexts: list[ContextRecord]) -> dict[str, tuple[int, ContextRecord]]:
    return {context.id: (index, context) for index, context in enumerate(contexts, start=1)}


def _should_keep_answer(answer_text: str) -> bool:
    stripped = str(answer_text or "").strip()
    return bool(stripped) and not is_idk_answer(stripped)


def build_document_candidates(
    *,
    claim_answers: list[ClaimAnswerRecord],
    doc_triple_answers: list[DocTripleAnswerRecord],
    contexts: list[ContextRecord],
) -> list[DocumentCandidateRecord]:
    logger.info(
        "Building document-grounded candidates from %d claim answers and %d doc-triple answers.",
        len(claim_answers),
        len(doc_triple_answers),
    )
    context_lookup = _build_context_lookup(contexts)
    grouped_raw_candidates: dict[str, list[tuple[int, str, str, str]]] = {}

    def _append_candidate(
        *,
        document_id: str,
        document_index: int,
        answer_text: str,
        member_candidate_id: str,
        member_type: str,
    ) -> None:
        grouped_raw_candidates.setdefault(document_id, []).append(
            (document_index, answer_text, member_candidate_id, member_type)
        )

    for claim_answer in claim_answers:
        if not _should_keep_answer(claim_answer.answer_text):
            continue
        if not claim_answer.context_ids:
            logger.warning("Skipping claim answer %s because it has no context_ids.", claim_answer.claim_id)
            continue
        document_id = claim_answer.context_ids[0]
        resolved = context_lookup.get(document_id)
        if resolved is None:
            logger.warning(
                "Skipping claim answer %s because document_id=%s was not found in contexts.",
                claim_answer.claim_id,
                document_id,
            )
            continue
        document_index, _context = resolved
        _append_candidate(
            document_id=document_id,
            document_index=document_index,
            answer_text=claim_answer.answer_text,
            member_candidate_id=claim_answer.claim_id,
            member_type="section-level",
        )

    for doc_triple_answer in doc_triple_answers:
        if not _should_keep_answer(doc_triple_answer.answer_text):
            continue
        document_id = str(doc_triple_answer.context_id or "").strip()
        if not document_id:
            logger.warning(
                "Skipping doc-triple answer %s because it has no context_id.",
                doc_triple_answer.doc_triple_id,
            )
            continue
        resolved = context_lookup.get(document_id)
        if resolved is None:
            logger.warning(
                "Skipping doc-triple answer %s because document_id=%s was not found in contexts.",
                doc_triple_answer.doc_triple_id,
                document_id,
            )
            continue
        document_index, _context = resolved
        _append_candidate(
            document_id=document_id,
            document_index=document_index,
            answer_text=doc_triple_answer.answer_text,
            member_candidate_id=doc_triple_answer.doc_triple_id,
            member_type="document-level",
        )

    document_candidates: list[DocumentCandidateRecord] = []
    for context in contexts:
        raw_candidates = grouped_raw_candidates.get(context.id, [])
        if not raw_candidates:
            continue
        seen_by_key: dict[str, DocumentCandidateRecord] = {}
        local_candidate_index = 0
        document_index = context_lookup[context.id][0]
        for _document_index, answer_text, member_candidate_id, member_type in raw_candidates:
            del _document_index
            normalized_key = _normalize_candidate_answer(answer_text)
            if not normalized_key:
                continue
            candidate = seen_by_key.get(normalized_key)
            if candidate is None:
                local_candidate_index += 1
                candidate = DocumentCandidateRecord(
                    candidate_id=f"document_{document_index}_candidate_{local_candidate_index}",
                    document_id=context.id,
                    document_index=document_index,
                    answer_text=str(answer_text or "").strip(),
                    member_candidate_ids=[],
                    member_types=[],
                )
                seen_by_key[normalized_key] = candidate
                document_candidates.append(candidate)
            candidate.member_candidate_ids.append(member_candidate_id)
            candidate.member_types.append(member_type)
    logger.info("Built %d deduplicated document candidates.", len(document_candidates))
    return document_candidates


def _parse_verdict(raw_output: str) -> str:
    match = VERDICT_PATTERN.search(str(raw_output or ""))
    if match is None:
        return "no"
    return match.group(1).strip().lower()


def _backcheck_candidate(
    *,
    query: str,
    query_target: str,
    candidate: DocumentCandidateRecord,
    context_lookup: dict[str, ContextRecord],
    backchecker_llm: Any,
) -> CandidateBackcheckRecord:
    context = context_lookup.get(candidate.document_id)
    if context is None:
        logger.warning(
            "Candidate %s references unknown document_id=%s; marking as no.",
            candidate.candidate_id,
            candidate.document_id,
        )
        return CandidateBackcheckRecord(
            candidate_id=candidate.candidate_id,
            document_id=candidate.document_id,
            document_index=candidate.document_index,
            answer_text=candidate.answer_text,
            verdict="no",
            raw_output="",
        )
    prompt = BACKCHECK_PROMPT.format(
        query=query,
        query_target=query_target,
        candidate_answer=candidate.answer_text,
        document=context.raw_document,
    )
    raw_output = generate_text(backchecker_llm, prompt).strip()
    verdict = _parse_verdict(raw_output)
    logger.debug(
        "Backchecked %s against document %s -> %s (%s)",
        candidate.candidate_id,
        candidate.document_id,
        verdict,
        _shorten(candidate.answer_text),
    )
    return CandidateBackcheckRecord(
        candidate_id=candidate.candidate_id,
        document_id=candidate.document_id,
        document_index=candidate.document_index,
        answer_text=candidate.answer_text,
        verdict=verdict,
        raw_output=raw_output,
    )


def backcheck_candidates(
    *,
    query: str,
    query_target: str,
    document_candidates: list[DocumentCandidateRecord],
    contexts: list[ContextRecord],
    backchecker_llm: Any,
    executor: Executor | None = None,
) -> list[CandidateBackcheckRecord]:
    logger.info("Backchecking %d document candidates.", len(document_candidates))
    context_lookup = {context.id: context for context in contexts}
    if executor is None:
        return [
            _backcheck_candidate(
                query=query,
                query_target=query_target,
                candidate=candidate,
                context_lookup=context_lookup,
                backchecker_llm=backchecker_llm,
            )
            for candidate in document_candidates
        ]
    futures = [
        executor.submit(
            _backcheck_candidate,
            query=query,
            query_target=query_target,
            candidate=candidate,
            context_lookup=context_lookup,
            backchecker_llm=backchecker_llm,
        )
        for candidate in document_candidates
    ]
    return [future.result() for future in futures]


def build_final_judge_candidates(
    *,
    document_candidates: list[DocumentCandidateRecord],
    candidate_backchecks: list[CandidateBackcheckRecord],
) -> list[DocumentCandidateRecord]:
    allowed_ids = {
        backcheck.candidate_id
        for backcheck in candidate_backchecks
        if str(backcheck.verdict or "").strip().lower() == "yes"
    }
    final_candidates = [
        candidate
        for candidate in document_candidates
        if candidate.candidate_id in allowed_ids
    ]
    logger.info(
        "Kept %d final judge candidates after backcheck filtering from %d document candidates.",
        len(final_candidates),
        len(document_candidates),
    )
    return final_candidates
