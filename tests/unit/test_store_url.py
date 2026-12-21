from app.rag.store import normalize_database_url


def test_normalize_database_url_accepts_sqlalchemy_and_postgres_schemes():
    assert (
        normalize_database_url("postgresql+asyncpg://user:pass@/inventory?host=/cloudsql/p:r:i")
        == "postgresql://user:pass@/inventory?host=/cloudsql/p:r:i"
    )
    assert normalize_database_url("postgres://user:pass@localhost/inventory") == (
        "postgresql://user:pass@localhost/inventory"
    )
