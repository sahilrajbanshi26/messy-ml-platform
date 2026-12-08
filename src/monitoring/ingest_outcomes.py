from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from src.database.persist_outcomes import persist_customer_outcome


def ingest_outcome_csv(path: str | Path, source: str | None = None) -> dict[str, int]:
    csv_path = Path(path)
    if not csv_path.is_file():
        raise FileNotFoundError(f"Outcome CSV does not exist: {csv_path}")
    labels = pd.read_csv(csv_path, dtype=str, keep_default_na=False)
    required = {"customer_id", "churned", "labeled_at"}
    if not required.issubset(labels.columns):
        raise ValueError(f"Outcome CSV is missing fields: {sorted(required - set(labels.columns))}")
    inserted = 0
    unchanged = 0
    for row in labels.itertuples(index=False):
        values = row._asdict()
        customer_id = str(values["customer_id"]).strip()
        churned = int(values["churned"])
        labeled_at = pd.to_datetime(values["labeled_at"], utc=True, errors="raise").to_pydatetime()
        if persist_customer_outcome(
            customer_id=customer_id,
            churned=churned,
            labeled_at=labeled_at,
            source=source or csv_path.name,
        ):
            inserted += 1
        else:
            unchanged += 1
    return {"inserted": inserted, "unchanged": unchanged}


def main() -> None:
    parser = argparse.ArgumentParser(description="Persist delayed customer churn outcomes.")
    parser.add_argument(
        "--csv-path", required=True, help="CSV with customer_id, churned, labeled_at."
    )
    parser.add_argument("--source", default=None, help="Label source name.")
    args = parser.parse_args()
    print(ingest_outcome_csv(args.csv_path, source=args.source))


if __name__ == "__main__":
    main()
