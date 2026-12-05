from __future__ import annotations

from functools import lru_cache

from pymongo import MongoClient
from pymongo.database import Database

from configs.settings import get_settings


def _get_mongo_uri_and_db() -> tuple[str, str]:
    cfg = get_settings()
    uri = getattr(cfg, "mongodb_uri", None) or getattr(cfg, "MONGODB_URI", "")
    db_name = (
        getattr(cfg, "mongodb_db_name", None)
        or getattr(cfg, "MONGODB_DB_NAME", "churn_mlops")
    )
    if not uri:
        raise ValueError("MongoDB URI is missing in settings.")
    return uri, db_name


@lru_cache
def get_mongo_client() -> MongoClient:
    uri, _ = _get_mongo_uri_and_db()
    return MongoClient(uri, serverSelectionTimeoutMS=5000)


def get_mongo_db() -> Database:
    _, db_name = _get_mongo_uri_and_db()
    return get_mongo_client()[db_name]
