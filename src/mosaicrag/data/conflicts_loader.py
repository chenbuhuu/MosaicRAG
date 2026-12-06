"""Load Conflicts questions and evidence."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from mosaicrag.data.base import DatasetAdapter
from mosaicrag.records import ContextRecord, PipelineExampleRecord
from mosaicrag.preprocess import split_text_into_contexts


def _clean_optional_string(value: Any) -> str:
    if value is None:
        return ""
    return str(value).strip()


def _clean_timestamp(value: Any) -> str:
    text = _clean_optional_string(value)
    if text.lower() in {"", "na", "n/a", "null", "none", "unknown"}:
        return ""
    return text


def _pick_context_text(raw_result: dict[str, Any]) -> tuple[str, str]:
    short_text = _clean_optional_string(raw_result.get("short_text", ""))
    if short_text:
        return short_text, "short_text"
    return _clean_optional_string(raw_result.get("snippet", "")), "snippet"


def parse_conflict_search_result(
    example_id: str,
    rank: int,
    raw_result: dict[str, Any],
    *,
    nlp: Any,
    max_sent_len: int,
) -> ContextRecord:
    result_id = f"{example_id}_result_{rank}"
    selected_text, selected_text_field = _pick_context_text(raw_result)
    source = _clean_optional_string(raw_result.get("url", "")) or result_id
    return split_text_into_contexts(
        document_id=result_id,
        source=source,
        text=selected_text,
        nlp=nlp,
        max_sent_len=max_sent_len,
        timestamp=_clean_timestamp(raw_result.get("date", "")),
        metadata={
            "title": _clean_optional_string(raw_result.get("title", "")),
            "rank": rank,
            "snippet": _clean_optional_string(raw_result.get("snippet", "")),
            "short_text": _clean_optional_string(raw_result.get("short_text", "")),
            "response_str": _clean_optional_string(raw_result.get("response_str", "")),
            "selected_text_field": selected_text_field,
            "raw_result_id": result_id,
        },
    )[0]


class ConflictsAdapter(DatasetAdapter):
    dataset_name = "conflicts"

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
                example_id = str(raw_item.get("id", f"conflicts_{row_index}") or f"conflicts_{row_index}")
                raw_results = list(raw_item.get("search_results", []) or [])
                if top_k != -1:
                    raw_results = raw_results[:top_k]

                contexts: list[ContextRecord] = []
                for rank, raw_result in enumerate(raw_results):
                    contexts.append(
                        parse_conflict_search_result(
                            example_id=example_id,
                            rank=rank,
                            raw_result=raw_result,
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
                        metadata={
                            "source": _clean_optional_string(raw_item.get("source", "")),
                        },
                    )
                )

                if case_num != -1 and len(examples) >= case_num:
                    break
        return examples


def load_conflicts_examples(
    data_path: str,
    *,
    case_num: int = -1,
    top_k: int = 5,
    dataset_split: str = "",
    nlp: Any,
    max_sent_len: int,
) -> list[PipelineExampleRecord]:
    return ConflictsAdapter().load_examples(
        data_path=data_path,
        case_num=case_num,
        top_k=top_k,
        dataset_split=dataset_split,
        nlp=nlp,
        max_sent_len=max_sent_len,
    )
