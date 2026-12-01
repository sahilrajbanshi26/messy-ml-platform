from configs.settings import get_settings


def test_settings_loads_defaults() -> None:
    settings = get_settings()
    assert settings.app_name == "churn-mlops-platform"
    assert settings.postgres_port == 5432
    assert "postgresql+psycopg2://" in settings.database_url