from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd

from src.ingestion.ingest_csv import ingest_dataframe_to_database


def json_records_to_dataframe(payload: Any) -> pd.DataFrame:
    if isinstance(payload, dict):
        if "records" in payload:
            if not isinstance(payload["records"], list):
                raise ValueError("JSON 'records' field must be an array of record objects.")
            payload = payload["records"]
        elif "data" in payload:
            if not isinstance(payload["data"], list):
                raise ValueError("JSON 'data' field must be an array of record objects.")
            payload = payload["data"]
        else:
            payload = [payload]
    if not isinstance(payload, list) or not all(isinstance(row, dict) for row in payload):
        raise ValueError("JSON source must be an object or an array of record objects.")
    return pd.DataFrame(payload)


def load_raw_json(json_path: str | Path) -> pd.DataFrame:
    path = Path(json_path)
    if not path.is_file():
        raise FileNotFoundError(f"JSON input does not exist: {path}")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Could not read JSON input {path}: {exc}") from exc
    return json_records_to_dataframe(payload)


def ingest_json_to_database(
    json_path: str | Path,
    batch_id: str | None = None,
) -> dict[str, int]:
    path = Path(json_path)
    return ingest_dataframe_to_database(
        load_raw_json(path),
        source_name=path.name,
        batch_id=batch_id,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest, validate, clean, and persist JSON data.")
    parser.add_argument("--json-path", required=True, help="Path to JSON records.")
    parser.add_argument("--batch-id", default=None, help="Optional idempotent batch identifier.")
    args = parser.parse_args()
    counts = ingest_json_to_database(args.json_path, batch_id=args.batch_id)
    print(f"Persisted JSON customer batch to PostgreSQL: {counts}")


if __name__ == "__main__":
    main()
