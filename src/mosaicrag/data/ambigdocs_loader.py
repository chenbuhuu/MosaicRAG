"""Load AmbigDocs questions and evidence."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable

from mosaicrag.data.base import DatasetAdapter
from mosaicrag.records import ContextRecord, PipelineExampleRecord
from mosaicrag.preprocess import split_text_into_contexts


def _clean_optional_string(value: Any) -> str:
    if value is None:
        return ""
    return str(value).strip()


def _iter_ambigdocs_rows(path: Path) -> Iterable[dict[str, Any]]:
    if path.suffix.lower() == ".json":
        payload = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(payload, list):
            raise ValueError(f"AmbigDocs file `{path}` must contain a JSON list.")
        for row in payload:
            if isinstance(row, dict):
                yield row
        return

    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            stripped = line.strip()
            if not stripped:
                continue
            row = json.loads(stripped)
            if isinstance(row, dict):
                yield row


def parse_ambigdocs_document(
    example_id: str,
    document_index: int,
    raw_document: dict[str, Any],
    *,
    nlp: Any,
    max_sent_len: int,
) -> ContextRecord:
    document_id = f"{example_id}_doc_{document_index}"
    pid = _clean_optional_string(raw_document.get("pid", ""))
    source = pid or document_id
    title = _clean_optional_string(raw_document.get("title", ""))
    text = _clean_optional_string(raw_document.get("text", ""))
    return split_text_into_contexts(
        document_id=document_id,
        source=source,
        text=text,
        nlp=nlp,
        max_sent_len=max_sent_len,
        metadata={
            "pid": pid,
            "title": title,
            "document_index": document_index,
        },
    )[0]


class AmbigDocsAdapter(DatasetAdapter):
    dataset_name = "ambigdocs"

    def load_examples(
        self,
        *,
        data_path: str,
        case_num: int,
        top_k: int,
        dataset_split: str,
        nlp: Any,
        max_sent_len: int,
    ) -> list[PipelineExampleRecord]:
        examples: list[PipelineExampleRecord] = []
        path = Path(data_path)
        for row_index, raw_item in enumerate(_iter_ambigdocs_rows(path)):
            qid = _clean_optional_string(raw_item.get("qid", ""))
            example_id = f"ambigdocs_{qid or row_index}"
            raw_documents = list(raw_item.get("documents", []) or [])
            if top_k != -1:
                raw_documents = raw_documents[:top_k]

            contexts: list[ContextRecord] = []
            for document_index, raw_document in enumerate(raw_documents):
                contexts.append(
                    parse_ambigdocs_document(
                        example_id=example_id,
                        document_index=document_index,
                        raw_document=raw_document,
                        nlp=nlp,
                        max_sent_len=max_sent_len,
                    )
                )

            examples.append(
                PipelineExampleRecord(
                    example_id=example_id,
                    dataset_name=self.dataset_name,
                    split=dataset_split or "",
                    query=_clean_optional_string(raw_item.get("question", "")),
                    contexts=contexts,
                    metadata={"qid": qid},
                )
            )

            if case_num != -1 and len(examples) >= case_num:
                break
        return examples


def load_ambigdocs_examples(
    data_path: str,
    *,
    case_num: int = -1,
    top_k: int = -1,
    dataset_split: str = "",
    nlp: Any,
    max_sent_len: int,
) -> list[PipelineExampleRecord]:
    return AmbigDocsAdapter().load_examples(
        data_path=data_path,
        case_num=case_num,
        top_k=top_k,
        dataset_split=dataset_split,
        nlp=nlp,
        max_sent_len=max_sent_len,
    )
