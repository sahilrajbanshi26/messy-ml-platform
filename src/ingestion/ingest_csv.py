from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
from sqlalchemy.orm import Session

from configs.settings import get_settings
from src.database.connection import get_session
from src.database.models import RawCustomerRecord


def build_batch_id(prefix: str = "batch") -> str:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return f"{prefix}_{stamp}"


def load_raw_csv(csv_path: Path) -> pd.DataFrame:
    """Load CSV preserving raw values (including blanks and weird strings) without cleaning."""
    if not csv_path.exists():
        raise FileNotFoundError(f"Raw CSV file not found: {csv_path}")
    return pd.read_csv(csv_path, dtype=object, keep_default_na=True)


def ingest_csv_to_postgres(
    csv_path: Path,
    batch_id: str | None = None,
    source_name: str = "csv_file",
    session: Session | None = None,
) -> tuple[str, int]:
    """Read raw CSV rows and insert immutable raw payloads into raw_customer_records."""
    active_batch_id = batch_id or build_batch_id()
    df = load_raw_csv(csv_path)

    records: list[RawCustomerRecord] = []
    for row in df.to_dict(orient="records"):
        cleaned_payload: dict[str, Any] = {
            str(k): (None if pd.isna(v) else v) for k, v in row.items()
        }
        records.append(
            RawCustomerRecord(
                batch_id=active_batch_id,
                source_name=source_name,
                raw_payload=cleaned_payload,
            )
        )

    def _write(db: Session) -> int:
        db.add_all(records)
        db.flush()
        return len(records)

    if session is not None:
        inserted = _write(session)
    else:
        with get_session() as db:
            inserted = _write(db)

    return active_batch_id, inserted


def main() -> None:
    settings = get_settings()
    parser = argparse.ArgumentParser(description="Ingest raw customer churn CSV into PostgreSQL.")
    parser.add_argument(
        "--file",
        type=Path,
        default=settings.raw_data_dir / "churn_messy_seed_42.csv",
        help="Path to raw CSV file.",
    )
    parser.add_argument(
        "--batch-id",
        type=str,
        default=None,
        help="Optional explicit batch ID for repeatable/idempotent tracking.",
    )
    parser.add_argument(
        "--source-name",
        type=str,
        default="synthetic_csv",
        help="Name of the ingestion source.",
    )
    args = parser.parse_args()

    batch_id, count = ingest_csv_to_postgres(
        csv_path=args.file,
        batch_id=args.batch_id,
        source_name=args.source_name,
    )
    print(f"Ingested {count} raw rows under batch_id='{batch_id}' from {args.file}")


if __name__ == "__main__":
    main()