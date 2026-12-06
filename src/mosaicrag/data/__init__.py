from .ambigdocs_loader import AmbigDocsAdapter, load_ambigdocs_examples, parse_ambigdocs_document
from .base import (
    DatasetAdapter,
    get_dataset_adapter,
    list_dataset_adapters,
    load_dataset_examples,
    register_dataset_adapter,
)
from .conflicts_loader import (
    ConflictsAdapter,
    load_conflicts_examples,
    parse_conflict_search_result,
)
from .ramdocs_loader import RAMDocsAdapter, load_ramdocs_examples, parse_ramdocs_document

register_dataset_adapter("ambigdocs", AmbigDocsAdapter)
register_dataset_adapter("ramdocs", RAMDocsAdapter)
register_dataset_adapter("conflicts", ConflictsAdapter)

__all__ = [
    "AmbigDocsAdapter",
    "ConflictsAdapter",
    "DatasetAdapter",
    "RAMDocsAdapter",
    "get_dataset_adapter",
    "list_dataset_adapters",
    "load_ambigdocs_examples",
    "load_conflicts_examples",
    "load_dataset_examples",
    "load_ramdocs_examples",
    "parse_ambigdocs_document",
    "parse_conflict_search_result",
    "parse_ramdocs_document",
    "register_dataset_adapter",
]
