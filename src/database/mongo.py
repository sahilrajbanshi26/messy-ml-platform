import os
from functools import lru_cache

from dotenv import load_dotenv
from pymongo import MongoClient

load_dotenv()


@lru_cache(maxsize=1)
def get_mongo_client() -> MongoClient:
    uri = os.getenv("MONGODB_URI")
    if not uri:
        raise ValueError("MONGODB_URI is not set in environment or .env")
    return MongoClient(uri, serverSelectionTimeoutMS=5000)


def get_mongo_db():
    db_name = os.getenv("MONGODB_DB_NAME", os.getenv("MONGODB_DATABASE", "churn_mlops"))
    return get_mongo_client()[db_name]


def ping_mongo() -> dict:
    db = get_mongo_db()
    db.command("ping")
    return {"status": "ok", "database": db.name}
