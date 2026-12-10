"""SQLAlchemy 2.0 database engine and session factory helpers."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager

from sqlalchemy import Engine, create_engine, text
from sqlalchemy.engine import URL
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session, sessionmaker

from common.settings import BaseAppSettings


def build_database_url(
    settings: BaseAppSettings,
    *,
    user: str | None = None,
    password: str | None = None,
    database: str | None = None,
    drivername: str = "postgresql+psycopg",
) -> URL:
    """Construct a SQLAlchemy URL safely escaping credentials."""
    return URL.create(
        drivername=drivername,
        username=user if user is not None else settings.postgres_user,
        password=password if password is not None else settings.postgres_password,
        host=settings.postgres_host,
        port=settings.postgres_port,
        database=database if database is not None else settings.postgres_db,
    )


def create_db_engine(
    settings: BaseAppSettings,
    *,
    user: str | None = None,
    password: str | None = None,
    database: str | None = None,
    pool_pre_ping: bool = True,
    pool_size: int = 5,
    max_overflow: int = 10,
    echo: bool = False,
) -> Engine:
    """Create a SQLAlchemy 2.0 Engine for the trading database."""
    url = build_database_url(settings, user=user, password=password, database=database)
    return create_engine(
        url,
        pool_pre_ping=pool_pre_ping,
        pool_size=pool_size,
        max_overflow=max_overflow,
        echo=echo,
    )


def create_session_factory(engine: Engine) -> sessionmaker[Session]:
    """Create a SQLAlchemy 2.0 session factory bound to ``engine``."""
    return sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)


@contextmanager
def session_scope(session_factory: sessionmaker[Session]) -> Iterator[Session]:
    """Provide a transactional scope around a series of database operations."""
    session = session_factory()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def check_db_connection(engine: Engine) -> bool:
    """Return True if the database responds to ``SELECT 1``, else False."""
    try:
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        return True
    except SQLAlchemyError:
        return False
