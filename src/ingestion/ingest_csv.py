from __future__ import annotations

import argparse
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from src.database.mongo import get_mongo_db


def build_batch_id() -> str:
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    return f"batch_{stamp}"


def load_raw_csv(csv_path: str | Path) -> pd.DataFrame:
    path = Path(csv_path)
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def ingest_csv_to_mongo(csv_path: str | Path, batch_id: str | None = None) -> int:
    active_batch_id = batch_id or build_batch_id()
    df = load_raw_csv(csv_path)
    records: list[dict[str, Any]] = [
        {str(key): value for key, value in row.items()} for row in df.to_dict(orient="records")
    ]
    now_utc = datetime.now(UTC)
    for row in records:
        row["batch_id"] = active_batch_id
        row["ingested_at"] = now_utc
    if not records:
        return 0
    db = get_mongo_db()
    db["raw_csv_rows"].insert_many(records)
    return len(records)


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest raw customer churn CSV into MongoDB.")
    parser.add_argument("--csv-path", required=True, help="Path to raw churn CSV file.")
    parser.add_argument("--batch-id", default=None, help="Optional batch identifier.")
    args = parser.parse_args()
    count = ingest_csv_to_mongo(args.csv_path, batch_id=args.batch_id)
    print(f"Inserted {count} raw rows into MongoDB.")


if __name__ == "__main__":
    main()
