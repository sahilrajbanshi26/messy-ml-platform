from configs.settings import Settings
from src.database.connection import build_engine


def test_settings_provide_database_url_for_sqlalchemy() -> None:
    settings = Settings()

    assert settings.database_url.startswith("postgresql+psycopg2://")


def test_build_engine_accepts_explicit_database_url() -> None:
    engine = build_engine("postgresql+psycopg2://user:password@localhost/database")

    assert engine.url.drivername == "postgresql+psycopg2"
    assert engine.url.username == "user"
    assert engine.url.host == "localhost"
    assert engine.url.database == "database"
