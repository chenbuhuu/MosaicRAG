"""Write predictions and run records."""

import json
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from mosaicrag.records import PipelineArtifacts


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)


def initialize_outputs(output_dir: Path, config: dict[str, Any]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    for name in ("artifacts.jsonl", "predictions.jsonl"):
        (output_dir / name).write_text("", encoding="utf-8")
    _write_json(output_dir / "config.json", config)


def append_artifact(output_dir: Path, artifact: PipelineArtifacts) -> None:
    if artifact.prediction is None:
        raise ValueError("A completed sample must have a prediction.")
    serialized = asdict(artifact)
    for name, row in (
        ("artifacts.jsonl", serialized),
        ("predictions.jsonl", serialized["prediction"]),
    ):
        line = json.dumps(row, ensure_ascii=False)
        with (output_dir / name).open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")


def finalize_outputs(output_dir: Path, config: dict[str, Any]) -> None:
    _write_json(output_dir / "config.json", {**config, "time": datetime.now(timezone.utc).isoformat()})
