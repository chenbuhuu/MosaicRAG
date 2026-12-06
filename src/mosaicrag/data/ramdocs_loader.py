"""Load RAMDocs questions and evidence."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from mosaicrag.data.base import DatasetAdapter
from mosaicrag.records import ContextRecord, PipelineExampleRecord
from mosaicrag.preprocess import split_text_into_contexts


def parse_ramdocs_document(
    example_id: str,
    document_index: int,
    raw_document: dict[str, Any],
    *,
    nlp: Any,
    max_sent_len: int,
) -> ContextRecord:
    document_id = f"{example_id}_doc_{document_index}"
    return split_text_into_contexts(
        document_id=document_id,
        source=document_id,
        text=str(raw_document.get("text", "") or ""),
        nlp=nlp,
        max_sent_len=max_sent_len,
        metadata={"document_index": document_index},
    )[0]


class RAMDocsAdapter(DatasetAdapter):
    dataset_name = "ramdocs"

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
        with path.open("r", encoding="utf-8") as handle:
            for row_index, line in enumerate(handle):
                raw_item = json.loads(line)
                example_id = str(raw_item.get("id", f"ramdocs_{row_index}") or f"ramdocs_{row_index}")
                raw_documents = list(raw_item.get("documents", []) or [])
                if top_k != -1:
                    raw_documents = raw_documents[:top_k]

                contexts: list[ContextRecord] = []
                for document_index, raw_document in enumerate(raw_documents):
                    contexts.append(
                        parse_ramdocs_document(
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
                        query=str(raw_item.get("question", "") or ""),
                        contexts=contexts,
                    )
                )

                if case_num != -1 and len(examples) >= case_num:
                    break
        return examples


def load_ramdocs_examples(
    data_path: str,
    *,
    case_num: int = -1,
    top_k: int = -1,
    dataset_split: str = "",
    nlp: Any,
    max_sent_len: int,
) -> list[PipelineExampleRecord]:
    return RAMDocsAdapter().load_examples(
        data_path=data_path,
        case_num=case_num,
        top_k=top_k,
        dataset_split=dataset_split,
        nlp=nlp,
        max_sent_len=max_sent_len,
    )
