"""Sentence splitting helpers backed by spaCy."""

from __future__ import annotations

from typing import Any

from mosaicrag.dependencies import MissingDependencyError, build_spacy_import
from mosaicrag.records import ContextRecord


def build_spacy_pipeline(model_name: str):
    spacy = build_spacy_import()
    try:
        return spacy.load(model_name)
    except OSError as exc:
        raise MissingDependencyError(
            f"Install the spaCy model {model_name!r} before running MosaicRAG."
        ) from exc


def _iter_sentences_from_doc(doc: Any):
    if not hasattr(doc, "sents"):
        raise TypeError("The provided spaCy doc object does not expose `.sents`.")
    return doc.sents


def _truncate_sentence_to_max_tokens(sent: Any, max_sent_len: int) -> tuple[str, bool]:
    sent_text = str(getattr(sent, "text", "")).strip()
    if not sent_text:
        return "", False

    try:
        token_count = sum(1 for _ in sent)
    except TypeError:
        token_count = len(sent_text.split())
    if token_count <= max_sent_len:
        return sent_text, False

    try:
        truncated = sent[:max_sent_len]
        truncated_text = str(getattr(truncated, "text", truncated)).strip()
        if truncated_text:
            return truncated_text, True
    except Exception:
        pass

    return " ".join(sent_text.split()[:max_sent_len]), True


def split_text_into_contexts(
    *,
    document_id: str,
    source: str,
    text: str,
    nlp,
    max_sent_len: int,
    timestamp: str = "",
    metadata: dict[str, Any] | None = None,
) -> list[ContextRecord]:
    raw_document = text or ""
    sentences: list[str] = []
    truncated_sentence_indices: list[int] = []
    doc = nlp(raw_document)
    base_metadata = dict(metadata or {})
    for sentence_index, sent in enumerate(_iter_sentences_from_doc(doc)):
        sent_text, is_truncated = _truncate_sentence_to_max_tokens(sent, max_sent_len)
        if not sent_text:
            continue
        if is_truncated:
            truncated_sentence_indices.append(sentence_index)
        sentences.append(sent_text)

    context_metadata = dict(base_metadata)
    context_metadata["document_id"] = document_id
    context_metadata["sentence_count"] = len(sentences)
    context_metadata["truncated_sentence_indices"] = truncated_sentence_indices
    context_metadata["has_truncated_sentences"] = bool(truncated_sentence_indices)
    return [
        ContextRecord(
            id=document_id,
            source=source or document_id,
            sentences=sentences,
            raw_document=raw_document,
            timestamp=timestamp,
            metadata=context_metadata,
        )
    ]
