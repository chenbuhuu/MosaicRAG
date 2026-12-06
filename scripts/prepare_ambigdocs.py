"""Select AmbigDocs records in ID-file order."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Iterator

DEFAULT_IDS = Path(__file__).resolve().parents[1] / "data" / "AmbigDocs_sample_ids.txt"


def iter_rows(path: Path) -> Iterator[dict[str, Any]]:
    with path.open(encoding="utf-8") as source:
        if path.suffix.lower() == ".json":
            rows = json.load(source)
            if not isinstance(rows, list):
                raise ValueError("The AmbigDocs JSON input must be an array.")
            yield from rows
        else:
            for line in source:
                if line.strip():
                    yield json.loads(line)


def prepare_ambigdocs(source: Path, ids_file: Path, output: Path) -> int:
    ids = [line.strip() for line in ids_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not ids or len(ids) != len(set(ids)):
        raise ValueError("The ID file must contain a nonempty list of unique IDs.")
    if output.resolve() in {source.resolve(), ids_file.resolve()}:
        raise ValueError("Choose an output path distinct from both inputs.")

    by_id: dict[str, dict[str, Any]] = {}
    for row in iter_rows(source):
        if not isinstance(row, dict) or row.get("qid") is None:
            raise ValueError("Every AmbigDocs record must contain a qid.")
        qid = str(row["qid"]).strip()
        if not qid or qid in by_id:
            raise ValueError(f"Invalid or duplicate AmbigDocs qid: {qid!r}.")
        by_id[qid] = row
    missing = [qid for qid in ids if qid not in by_id]
    if missing:
        raise ValueError(f"{len(missing)} requested IDs are absent: {', '.join(missing[:10])}.")

    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as target:
        for qid in ids:
            target.write(json.dumps(by_id[qid], ensure_ascii=False) + "\n")
    return len(ids)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data_path", required=True, type=Path)
    parser.add_argument("--output_path", required=True, type=Path)
    parser.add_argument("--ids_file", type=Path, default=DEFAULT_IDS)
    args = parser.parse_args()
    try:
        count = prepare_ambigdocs(args.data_path, args.ids_file, args.output_path)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    print(f"Wrote {count} samples to {args.output_path}.")


if __name__ == "__main__":
    main()
