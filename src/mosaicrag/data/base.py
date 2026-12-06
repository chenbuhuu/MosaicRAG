"""Dataset adapter abstractions."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from mosaicrag.records import PipelineExampleRecord


class DatasetAdapter(ABC):
    """Converts a raw dataset into the unified pipeline input schema."""

    dataset_name: str = ""

    @abstractmethod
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
        raise NotImplementedError


_ADAPTER_REGISTRY: dict[str, type[DatasetAdapter]] = {}


def register_dataset_adapter(name: str, adapter_cls: type[DatasetAdapter]) -> None:
    normalized_name = name.strip().lower()
    if not normalized_name:
        raise ValueError("Dataset adapter name cannot be empty.")
    _ADAPTER_REGISTRY[normalized_name] = adapter_cls


def get_dataset_adapter(name: str) -> type[DatasetAdapter]:
    normalized_name = name.strip().lower()
    if normalized_name not in _ADAPTER_REGISTRY:
        raise ValueError(
            f"Unsupported dataset adapter `{name}`. Available adapters: {sorted(_ADAPTER_REGISTRY)}"
        )
    return _ADAPTER_REGISTRY[normalized_name]


def list_dataset_adapters() -> list[str]:
    return sorted(_ADAPTER_REGISTRY)


def load_dataset_examples(
    *,
    dataset_name: str,
    data_path: str,
    case_num: int,
    top_k: int,
    dataset_split: str,
    nlp: Any,
    max_sent_len: int,
) -> list[PipelineExampleRecord]:
    adapter_cls = get_dataset_adapter(dataset_name)
    adapter = adapter_cls()
    return adapter.load_examples(
        data_path=data_path,
        case_num=case_num,
        top_k=top_k,
        dataset_split=dataset_split,
        nlp=nlp,
        max_sent_len=max_sent_len,
    )
