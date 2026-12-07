from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_env: str = Field(default="development", alias="APP_ENV")
    app_name: str = Field(default="churn-mlops-platform", alias="APP_NAME")
    log_level: str = Field(default="INFO", alias="LOG_LEVEL")

    mongodb_uri: str = Field(default="mongodb://localhost:27017", alias="MONGODB_URI")
    mongodb_db_name: str = Field(default="churn_mlops", alias="MONGODB_DB_NAME")

    postgres_host: str = Field(default="localhost", alias="POSTGRES_HOST")
    postgres_port: int = Field(default=5432, alias="POSTGRES_PORT")
    postgres_db: str = Field(default="churn_mlops", alias="POSTGRES_DB")
    postgres_user: str = Field(default="mlops_user", alias="POSTGRES_USER")
    postgres_password: str = Field(default="change_me_local_only", alias="POSTGRES_PASSWORD")

    mlflow_tracking_uri: str = Field(default="http://localhost:5000", alias="MLFLOW_TRACKING_URI")
    mlflow_experiment_name: str = Field(
        default="customer_churn_prediction", alias="MLFLOW_EXPERIMENT_NAME"
    )

    raw_data_dir: Path = Field(default=PROJECT_ROOT / "data/raw", alias="RAW_DATA_DIR")
    quarantine_data_dir: Path = Field(
        default=PROJECT_ROOT / "data/quarantine", alias="QUARANTINE_DATA_DIR"
    )
    processed_data_dir: Path = Field(
        default=PROJECT_ROOT / "data/processed", alias="PROCESSED_DATA_DIR"
    )

    api_host: str = Field(default="0.0.0.0", alias="API_HOST")
    api_port: int = Field(default=8000, alias="API_PORT")

    @property
    def database_url(self) -> str:
        return (
            f"postgresql+psycopg2://{self.postgres_user}:{self.postgres_password}"
            f"@{self.postgres_host}:{self.postgres_port}/{self.postgres_db}"
        )


@lru_cache
def get_settings() -> Settings:
    return Settings()
