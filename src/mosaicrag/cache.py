"""Model- and dataset-specific caches for section and document triples."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from hashlib import sha256
import json
import logging
import os
from pathlib import Path
import re
import tempfile
from threading import RLock
from typing import Callable, TypeVar
from urllib.parse import quote

from mosaicrag.records import DocTripleRecord, SectionTripleRecord

logger = logging.getLogger(__name__)

DEFAULT_TRIPLE_CACHE_DIR = Path("cache")

TripleType = TypeVar("TripleType", SectionTripleRecord, DocTripleRecord)


def _read_cache_payload(cache_path: Path) -> dict[str, list[dict[str, object]]]:
    if not cache_path.exists():
        return {}
    try:
        with cache_path.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
    except json.JSONDecodeError:
        logger.warning("Triple cache file %s is invalid JSON; treating it as empty.", cache_path)
        return {}
    if not isinstance(payload, dict):
        logger.warning("Triple cache file %s does not contain a JSON object; treating it as empty.", cache_path)
        return {}
    return payload


def _deserialize_cache_payload(
    *,
    cache_path: Path,
    record_factory: Callable[..., TripleType],
    cache_label: str,
) -> dict[str, list[TripleType]]:
    payload = _read_cache_payload(cache_path)
    records_by_query: dict[str, list[TripleType]] = {}
    for query, raw_records in payload.items():
        if not isinstance(raw_records, list):
            logger.warning(
                "Cached %s for query %r in %s are malformed; ignoring cache entry.",
                cache_label,
                query,
                cache_path,
            )
            continue
        try:
            records_by_query[query] = [
                record_factory(**raw_record)
                for raw_record in raw_records
            ]
        except (TypeError, ValueError) as exc:
            logger.warning(
                "Cached %s for query %r in %s could not be deserialized (%s); "
                "ignoring cache entry.",
                cache_label,
                query,
                cache_path,
                exc,
            )
    return records_by_query


def _atomic_write_records(
    cache_path: Path,
    records_by_query: dict[str, list[TripleType]],
) -> None:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=cache_path.parent,
            prefix=f".{cache_path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temporary_path = Path(handle.name)
            payload = {
                query: [asdict(record) for record in records]
                for query, records in records_by_query.items()
            }
            json.dump(payload, handle, ensure_ascii=False, indent=2)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_path, cache_path)
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()


@dataclass(slots=True)
class TripleCacheStore:
    """Preloaded triple caches for one model, endpoint, and dataset."""

    dataset_name: str
    model_name: str
    base_url: str
    cache_root: str | Path | None = None
    read_only: bool = False
    section_records: dict[str, list[SectionTripleRecord]] = field(init=False)
    doc_records: dict[str, list[DocTripleRecord]] = field(init=False)
    section_cache_path: Path = field(init=False)
    doc_cache_path: Path = field(init=False)
    _lock: RLock = field(default_factory=RLock, init=False, repr=False)

    def __post_init__(self) -> None:
        dataset_name = self.dataset_name.strip().lower()
        if not dataset_name:
            raise ValueError("dataset_name cannot be empty when resolving triple cache paths.")
        if not self.model_name.strip() or not self.base_url.strip():
            raise ValueError("An API model name and endpoint are required for the triple cache.")

        cache_root = Path(self.cache_root) if self.cache_root is not None else DEFAULT_TRIPLE_CACHE_DIR
        if not self.read_only:
            cache_root.mkdir(parents=True, exist_ok=True)
        model_label = re.sub(r"[^A-Za-z0-9._-]+", "-", self.model_name).strip("._-")[:64] or "model"
        model_identity = json.dumps([self.model_name, self.base_url], ensure_ascii=False)
        fingerprint = sha256(model_identity.encode("utf-8")).hexdigest()[:16]
        model_cache_dir = cache_root / f"{model_label}-{fingerprint}"
        dataset_stem = quote(dataset_name, safe="")
        self.section_cache_path = model_cache_dir / f"{dataset_stem}_triple.json"
        self.doc_cache_path = model_cache_dir / f"{dataset_stem}_doc_triple.json"

        self.section_records = _deserialize_cache_payload(
            cache_path=self.section_cache_path,
            record_factory=SectionTripleRecord,
            cache_label="section triples",
        )
        self.doc_records = _deserialize_cache_payload(
            cache_path=self.doc_cache_path,
            record_factory=DocTripleRecord,
            cache_label="doc triples",
        )
        logger.info(
            "Preloaded triple caches for %s in %s: section_queries=%d doc_queries=%d",
            dataset_name,
            model_cache_dir,
            len(self.section_records),
            len(self.doc_records),
        )

    def get_section(self, query: str) -> list[SectionTripleRecord] | None:
        with self._lock:
            records = self.section_records.get(query)
            return None if records is None else list(records)

    def get_doc(self, query: str) -> list[DocTripleRecord] | None:
        with self._lock:
            records = self.doc_records.get(query)
            return None if records is None else list(records)

    def save_section(self, query: str, records: list[SectionTripleRecord]) -> None:
        if self.read_only:
            raise RuntimeError("Cannot write section triples: cache is read-only.")
        with self._lock:
            updated = {**self.section_records, query: list(records)}
            _atomic_write_records(self.section_cache_path, updated)
            self.section_records = updated
        logger.info(
            "Saved %d section triple records for query=%r at %s",
            len(records),
            query,
            self.section_cache_path,
        )

    def save_doc(self, query: str, records: list[DocTripleRecord]) -> None:
        if self.read_only:
            raise RuntimeError("Cannot write doc triples: cache is read-only.")
        with self._lock:
            updated = {**self.doc_records, query: list(records)}
            _atomic_write_records(self.doc_cache_path, updated)
            self.doc_records = updated
        logger.info(
            "Saved %d doc triple records for query=%r at %s",
            len(records),
            query,
            self.doc_cache_path,
        )
