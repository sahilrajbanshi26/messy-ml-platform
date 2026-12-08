from collections.abc import Generator
from contextlib import contextmanager

from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, declarative_base, sessionmaker

from configs.settings import get_settings

Base = declarative_base()


def build_engine(database_url: str | None = None) -> Engine:
    url = database_url or get_settings().database_url
    return create_engine(
        url,
        pool_pre_ping=True,
        pool_size=5,
        max_overflow=10,
    )


engine: Engine = build_engine()
SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False, class_=Session)


@contextmanager
def get_session(target_engine: Engine | None = None) -> Generator[Session, None, None]:
    if target_engine is None:
        session = SessionLocal()
    else:
        session = Session(bind=target_engine, autoflush=False, autocommit=False)
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def check_database_connection(target_engine: Engine | None = None) -> bool:
    active_engine = target_engine or engine
    with active_engine.connect() as conn:
        result = conn.execute(text("SELECT 1")).scalar()
        return result == 1
