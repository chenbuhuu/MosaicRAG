"""MosaicMind answer synthesis."""

from __future__ import annotations

import re
from dataclasses import dataclass

from mosaicrag.generation import ConfiguredGenerator, generate_text
from mosaicrag.prompts import FINAL_ANSWER_PROMPT, FINAL_ANSWER_PROMPT_NO_CANDIDATES
from mosaicrag.records import ContextRecord, DocumentCandidateRecord

ANSWER_TAG_PATTERN = re.compile(r"<\s*ANSWER\s*>(.*?)<\s*/\s*ANSWER\s*>", re.IGNORECASE | re.DOTALL)


@dataclass(slots=True)
class FinalAnswerResult:
    reasoning: str
    answer: str
    raw_output: str = ""


def _extract_answer_tagged_output(text: str) -> str:
    matches = list(ANSWER_TAG_PATTERN.finditer(str(text or "")))
    for match in reversed(matches):
        answer = match.group(1).strip()
        if answer:
            return answer
    return ""


def _render_documents_text(contexts: list[ContextRecord]) -> str:
    rendered_documents: list[str] = []
    for index, context in enumerate(contexts, start=1):
        lines = [f"[DOCUMENT {index}]"]
        title = str((context.metadata or {}).get("title") or "").strip()
        if title:
            lines.append(title)
        lines.append(str(context.raw_document or "").strip())
        rendered_documents.append("\n".join(lines))
    return "\n\n".join(rendered_documents)


def _render_candidates_text(final_judge_candidates: list[DocumentCandidateRecord]) -> str:
    rendered_candidates: list[str] = []
    for index, candidate in enumerate(final_judge_candidates, start=1):
        rendered_candidates.append(
            "\n".join(
                [
                    f"[CANDIDATE {index}]",
                    f"answer: {candidate.answer_text}",
                    f"document: DOCUMENT {candidate.document_index}",
                ]
            )
        )
    return "\n\n".join(rendered_candidates)


def _build_final_answer_prompt(
    *,
    query: str,
    query_target: str,
    documents_text: str,
    candidates_text: str,
) -> str:
    return FINAL_ANSWER_PROMPT.format(
        documents=documents_text,
        candidates=candidates_text,
        query=query,
        query_target=query_target,
    )


def _build_final_answer_no_candidates_prompt(
    *,
    query: str,
    query_target: str,
    documents_text: str,
) -> str:
    return FINAL_ANSWER_PROMPT_NO_CANDIDATES.format(
        documents=documents_text,
        query=query,
        query_target=query_target,
    )


def generate_final_answer(
    *,
    query: str,
    query_target: str,
    contexts: list[ContextRecord],
    final_judge_candidates: list[DocumentCandidateRecord],
    judger_llm: ConfiguredGenerator,
) -> FinalAnswerResult:
    documents = _render_documents_text(contexts)
    if final_judge_candidates:
        prompt = _build_final_answer_prompt(
            query=query,
            query_target=query_target,
            documents_text=documents,
            candidates_text=_render_candidates_text(final_judge_candidates),
        )
    else:
        prompt = _build_final_answer_no_candidates_prompt(
            query=query, query_target=query_target, documents_text=documents,
        )
    output = generate_text(judger_llm, prompt).strip()
    answer = _extract_answer_tagged_output(output)
    return FinalAnswerResult(
        reasoning=output if answer else "",
        answer=answer,
        raw_output="" if answer else output,
    )
