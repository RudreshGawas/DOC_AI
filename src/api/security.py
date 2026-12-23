"""API authentication and document-level access control helpers."""

from __future__ import annotations

from fastapi import Header, HTTPException, Request, status

from src.config import Settings, get_settings


class AuthContext:
    def __init__(self, api_key: str, is_admin: bool) -> None:
        self.api_key = api_key
        self.is_admin = is_admin
        self.actor_label = api_key[:12] + "..." if len(api_key) > 12 else api_key


def verify_api_key(
    request: Request,
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
) -> AuthContext:
    """Validate X-API-Key header when AUTH_ENABLED=true."""
    settings: Settings = getattr(request.app.state, "settings", None) or get_settings()
    if not settings.auth_enabled:
        return AuthContext(api_key="dev-unauthenticated", is_admin=True)

    valid_keys = settings.api_key_list
    if not x_api_key or x_api_key not in valid_keys:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing X-API-Key header.",
        )
    is_admin = "admin" in x_api_key.lower() or x_api_key == valid_keys[-1]
    return AuthContext(api_key=x_api_key, is_admin=is_admin)


def check_document_access(auth: AuthContext, owner_key: str) -> None:
    """Enforce document-level access control for non-admin API keys."""
    if auth.is_admin or owner_key in ("public", auth.api_key):
        return
    raise HTTPException(
        status_code=status.HTTP_403_FORBIDDEN,
        detail="Access denied for this document under current API key scope.",
    )
