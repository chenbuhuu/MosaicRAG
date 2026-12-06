"""Shared datamodels."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(slots=True)
class ContextRecord:
    id: str
    source: str
    sentences: list[str] = field(default_factory=list)
    raw_document: str = ""
    timestamp: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class PipelineExampleRecord:
    example_id: str
    dataset_name: str
    split: str
    query: str
    contexts: list[ContextRecord] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class QueryEntityRecord:
    name: str
    entity_type: str = ""


@dataclass(slots=True)
class QueryAnalysisRecord:
    query_target: str
    query_entities: list[QueryEntityRecord] = field(default_factory=list)
    query_relations: list[str] = field(default_factory=list)


@dataclass(slots=True)
class SectionTripleRecord:
    triple_id: str
    context_id: str
    source: str
    timestamp: str
    subject: str
    subject_type: str
    predicate: str
    object: str
    object_type: str
    observation_timestamps: list[float] = field(default_factory=list)


@dataclass(slots=True)
class DocTripleRecord:
    context_id: str
    subject: str
    predicate: str
    object: str
    source: str


@dataclass(slots=True)
class ClaimRecord:
    claim_id: str
    triple_ids: list[str] = field(default_factory=list)
    context_ids: list[str] = field(default_factory=list)
    claim_text: str = ""
    hop_count: int = 0


@dataclass(slots=True)
class ClaimAnswerRecord:
    claim_id: str
    context_ids: list[str] = field(default_factory=list)
    source: str = ""
    answer_text: str = ""
    claim_text: str = ""


@dataclass(slots=True)
class DocTripleAnswerRecord:
    doc_triple_id: str
    context_id: str = ""
    source: str = ""
    answer_text: str = ""
    triple_text: str = ""


@dataclass(slots=True)
class DocumentCandidateRecord:
    candidate_id: str
    document_id: str
    document_index: int
    answer_text: str
    member_candidate_ids: list[str] = field(default_factory=list)
    member_types: list[str] = field(default_factory=list)


@dataclass(slots=True)
class CandidateBackcheckRecord:
    candidate_id: str
    document_id: str
    document_index: int
    answer_text: str
    verdict: str = ""
    raw_output: str = ""


@dataclass(slots=True)
class PredictionRecord:
    example_id: str
    dataset_name: str
    query: str
    prediction: str


@dataclass(slots=True)
class PipelineArtifacts:
    example: PipelineExampleRecord
    query_analysis: QueryAnalysisRecord | None = None
    section_triples: list[SectionTripleRecord] = field(default_factory=list)
    doc_triples: list[DocTripleRecord] = field(default_factory=list)
    recalled_section_triple_ids: list[str] = field(default_factory=list)
    claims: list[ClaimRecord] = field(default_factory=list)
    claim_answers: list[ClaimAnswerRecord] = field(default_factory=list)
    doc_triple_answers: list[DocTripleAnswerRecord] = field(default_factory=list)
    document_candidates: list[DocumentCandidateRecord] = field(default_factory=list)
    candidate_backchecks: list[CandidateBackcheckRecord] = field(default_factory=list)
    final_judge_candidates: list[DocumentCandidateRecord] = field(default_factory=list)
    final_judge_reasoning: str = ""
    final_raw_output: str = ""
    final_judge_answer: str = ""
    prediction: PredictionRecord | None = None
