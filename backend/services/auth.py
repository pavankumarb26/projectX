import base64
import hashlib
import hmac
import json
import time
from typing import Literal, Optional

from fastapi import Depends, HTTPException, WebSocket
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel

from backend.config import Settings, get_settings

UserRole = Literal["family", "reviewer"]

_bearer_scheme = HTTPBearer(auto_error=False)


class AuthUser(BaseModel):
    user_id: str
    role: UserRole = "family"
    display_name: str = ""


def _b64url_encode(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _b64url_decode(data: str) -> bytes:
    pad = "=" * (-len(data) % 4)
    return base64.urlsafe_b64decode(data + pad)


def create_access_token(
    user_id: str,
    role: UserRole,
    secret: str,
    display_name: str = "",
    ttl_seconds: int = 86400 * 7,
) -> str:
    payload = {
        "sub": user_id,
        "role": role,
        "name": display_name,
        "exp": int(time.time()) + ttl_seconds,
    }
    raw = json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8")
    body = _b64url_encode(raw)
    sig = hmac.new(secret.encode("utf-8"), body.encode("ascii"), hashlib.sha256).digest()
    return f"{body}.{_b64url_encode(sig)}"


def decode_access_token(token: str, secret: str) -> AuthUser:
    try:
        body, sig_b64 = token.split(".", 1)
    except ValueError as exc:
        raise ValueError("Malformed token") from exc

    expected_sig = hmac.new(
        secret.encode("utf-8"), body.encode("ascii"), hashlib.sha256
    ).digest()
    provided_sig = _b64url_decode(sig_b64)
    if not hmac.compare_digest(expected_sig, provided_sig):
        raise ValueError("Invalid token signature")

    payload = json.loads(_b64url_decode(body).decode("utf-8"))
    if int(payload.get("exp", 0)) < int(time.time()):
        raise ValueError("Token expired")

    role = payload.get("role", "family")
    if role not in ("family", "reviewer"):
        raise ValueError("Invalid role")

    sub = str(payload.get("sub") or "").strip()
    if not sub:
        raise ValueError("Missing subject")

    return AuthUser(
        user_id=sub,
        role=role,
        display_name=str(payload.get("name") or ""),
    )


async def get_current_user(
    credentials: Optional[HTTPAuthorizationCredentials] = Depends(_bearer_scheme),
    settings: Settings = Depends(get_settings),
) -> AuthUser:
    if credentials is None or not credentials.credentials:
        raise HTTPException(status_code=401, detail="Authentication required")
    try:
        return decode_access_token(credentials.credentials, settings.auth_secret)
    except Exception as exc:
        raise HTTPException(status_code=401, detail=f"Invalid or expired token: {exc}")


async def require_reviewer(
    user: AuthUser = Depends(get_current_user),
) -> AuthUser:
    if user.role != "reviewer":
        raise HTTPException(
            status_code=403,
            detail="Reviewer role required for government knowledge verification",
        )
    return user


def authenticate_websocket(websocket: WebSocket, settings: Settings) -> Optional[AuthUser]:
    token = websocket.query_params.get("token")
    if not token:
        auth_header = websocket.headers.get("authorization", "")
        if auth_header.lower().startswith("bearer "):
            token = auth_header[7:].strip()
    if not token:
        return None
    try:
        return decode_access_token(token, settings.auth_secret)
    except Exception:
        return None
