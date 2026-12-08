from __future__ import annotations

import argparse
import json
import os
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

import pandas as pd

from src.ingestion.ingest_csv import ingest_dataframe_to_database
from src.ingestion.ingest_json import json_records_to_dataframe


def fetch_api_records(url: str, timeout: float = 30.0) -> pd.DataFrame:
    if not url.startswith(("https://", "http://")):
        raise ValueError("API source URL must use HTTP or HTTPS.")
    headers = {"Accept": "application/json"}
    token = os.getenv("INGEST_API_TOKEN", "").strip()
    if token:
        headers["Authorization"] = f"Bearer {token}"
    request = Request(url, headers=headers)
    with urlopen(request, timeout=timeout) as response:
        payload = response.read().decode("utf-8")
    return json_records_to_dataframe(json.loads(payload))


def ingest_api_to_database(
    url: str,
    batch_id: str | None = None,
    timeout: float = 30.0,
) -> dict[str, int]:
    records = fetch_api_records(url, timeout=timeout)
    host = urlsplit(url).hostname or "api"
    return ingest_dataframe_to_database(
        records,
        source_name=f"api:{host}",
        batch_id=batch_id,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest customer records from an HTTP JSON API.")
    parser.add_argument("--url", required=True, help="HTTP(S) URL returning JSON records.")
    parser.add_argument("--batch-id", default=None, help="Optional idempotent batch identifier.")
    parser.add_argument("--timeout", type=float, default=30.0)
    args = parser.parse_args()
    counts = ingest_api_to_database(args.url, batch_id=args.batch_id, timeout=args.timeout)
    print(f"Persisted API customer batch to PostgreSQL: {counts}")


if __name__ == "__main__":
    main()
