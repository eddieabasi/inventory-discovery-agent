"""Secret Manager access. Values are never logged."""

from __future__ import annotations

import logging

logger = logging.getLogger(__name__)


async def access_secret(resource_name: str) -> str:
    """Read a Secret Manager version. `resource_name` is the full resource path."""
    if not resource_name:
        raise ValueError("Secret resource name is empty")

    from google.cloud import secretmanager

    client = secretmanager.SecretManagerServiceAsyncClient()
    response = await client.access_secret_version(request={"name": resource_name})
    logger.info("loaded secret from Secret Manager", extra={"secret": resource_name})
    return response.payload.data.decode("utf-8")


async def resolve_database_url(database_url: str, secret_name: str) -> str:
    """Prefer an explicit DATABASE_URL; otherwise load it from Secret Manager."""
    if database_url:
        return database_url
    if secret_name:
        return await access_secret(secret_name)
    return ""
