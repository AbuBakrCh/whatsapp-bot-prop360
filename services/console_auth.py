"""Google Sign-In verification, session JWTs, and console ACL helpers."""

from __future__ import annotations

import os
import time
from datetime import datetime, timedelta, timezone
from typing import Any, Optional

import jwt
from fastapi import HTTPException, Request
from google.auth.transport import requests as google_requests
from google.oauth2 import id_token as google_id_token

from services.console_components import ALL_COMPONENT_IDS, COMPONENT_CATALOG

SEED_SUPERADMINS = (
    "ka@investgreece.gr",
    "m.abubakr916@gmail.com",
)

SUPERADMINS_COLLECTION = "console_superadmins"
USER_ACCESS_COLLECTION = "console_user_access"

JWT_ALGORITHM = "HS256"
JWT_EXPIRE_HOURS = 12


def _google_client_id() -> str:
    return (os.getenv("GOOGLE_CLIENT_ID") or "").strip()


def _jwt_secret() -> str:
    secret = (os.getenv("CONSOLE_JWT_SECRET") or "").strip()
    if not secret:
        raise RuntimeError("CONSOLE_JWT_SECRET is not configured")
    return secret


def normalize_email(email: str | None) -> str:
    return (email or "").strip().lower()


async def seed_superadmins(bot_db) -> None:
    col = bot_db[SUPERADMINS_COLLECTION]
    await col.create_index("email", unique=True)
    await bot_db[USER_ACCESS_COLLECTION].create_index("email", unique=True)
    for email in SEED_SUPERADMINS:
        await col.update_one(
            {"email": normalize_email(email)},
            {
                "$setOnInsert": {
                    "email": normalize_email(email),
                    "seeded": True,
                    "createdAt": datetime.now(timezone.utc),
                }
            },
            upsert=True,
        )


async def is_superadmin(bot_db, email: str) -> bool:
    doc = await bot_db[SUPERADMINS_COLLECTION].find_one(
        {"email": normalize_email(email)}
    )
    return doc is not None


async def list_superadmins(bot_db) -> list[str]:
    cursor = bot_db[SUPERADMINS_COLLECTION].find({}, {"email": 1}).sort("email", 1)
    return [normalize_email(doc.get("email")) for doc in await cursor.to_list(length=500)]


async def add_superadmin(bot_db, email: str) -> str:
    normalized = normalize_email(email)
    if not normalized or "@" not in normalized:
        raise HTTPException(status_code=400, detail="Valid email is required")
    await bot_db[SUPERADMINS_COLLECTION].update_one(
        {"email": normalized},
        {
            "$setOnInsert": {
                "email": normalized,
                "seeded": False,
                "createdAt": datetime.now(timezone.utc),
            }
        },
        upsert=True,
    )
    return normalized


async def remove_superadmin(bot_db, email: str) -> None:
    normalized = normalize_email(email)
    if normalized in {normalize_email(e) for e in SEED_SUPERADMINS}:
        raise HTTPException(
            status_code=400,
            detail="Cannot remove the seeded superadmin accounts",
        )
    result = await bot_db[SUPERADMINS_COLLECTION].delete_one({"email": normalized})
    if result.deleted_count == 0:
        raise HTTPException(status_code=404, detail="Superadmin not found")


async def get_user_component_ids(bot_db, email: str) -> list[str]:
    doc = await bot_db[USER_ACCESS_COLLECTION].find_one(
        {"email": normalize_email(email)}
    )
    if not doc:
        return []
    ids = doc.get("componentIds") or []
    allowed = set(ALL_COMPONENT_IDS)
    return [c for c in ids if c in allowed]


async def set_user_component_ids(bot_db, email: str, component_ids: list[str]) -> list[str]:
    normalized = normalize_email(email)
    if not normalized:
        raise HTTPException(status_code=400, detail="Email is required")
    # access-control is reserved for superadmins only
    allowed = set(ALL_COMPONENT_IDS) - {"access-control"}
    cleaned = sorted({c for c in component_ids if c in allowed})
    await bot_db[USER_ACCESS_COLLECTION].update_one(
        {"email": normalized},
        {
            "$set": {
                "email": normalized,
                "componentIds": cleaned,
                "updatedAt": datetime.now(timezone.utc),
            }
        },
        upsert=True,
    )
    return cleaned


async def find_prop_user(prop_db, email: str) -> Optional[dict[str, Any]]:
    normalized = normalize_email(email)
    if not normalized:
        return None
    # Case-insensitive exact match
    doc = await prop_db.users.find_one(
        {"email": {"$regex": f"^{normalized}$", "$options": "i"}},
        {
            "email": 1,
            "displayName": 1,
            "photoURL": 1,
            "status": 1,
            "firebaseId": 1,
            "merchantId": 1,
        },
    )
    return doc


def _status_allows_login(user_doc: dict[str, Any]) -> bool:
    status = user_doc.get("status")
    if status is None:
        return True
    return str(status).strip().lower() == "active"


def verify_google_id_token(token: str) -> dict[str, Any]:
    client_id = _google_client_id()
    if not client_id:
        raise HTTPException(
            status_code=500,
            detail="GOOGLE_CLIENT_ID is not configured on the server",
        )

    # google-auth fetches https://www.googleapis.com/oauth2/v1/certs over HTTPS.
    # Transient SSL/network flakes are common; retry a few times before failing.
    last_exc: Exception | None = None
    for attempt in range(3):
        try:
            return google_id_token.verify_oauth2_token(
                token,
                google_requests.Request(),
                client_id,
            )
        except ValueError as exc:
            raise HTTPException(status_code=401, detail="Invalid Google ID token") from exc
        except Exception as exc:
            # TransportError / SSLError / connection failures
            last_exc = exc
            if attempt < 2:
                time.sleep(0.4 * (attempt + 1))
                continue
            break

    raise HTTPException(
        status_code=503,
        detail=(
            "Could not reach Google to verify sign-in. "
            "Check network/VPN/firewall access to www.googleapis.com and try again."
        ),
    ) from last_exc


def create_session_token(
    *,
    email: str,
    name: str | None = None,
    picture: str | None = None,
    is_superadmin_flag: bool = False,
) -> str:
    now = datetime.now(timezone.utc)
    payload = {
        "sub": normalize_email(email),
        "email": normalize_email(email),
        "name": name or "",
        "picture": picture or "",
        "isSuperadmin": bool(is_superadmin_flag),
        "iat": now,
        "exp": now + timedelta(hours=JWT_EXPIRE_HOURS),
    }
    return jwt.encode(payload, _jwt_secret(), algorithm=JWT_ALGORITHM)


def decode_session_token(token: str) -> dict[str, Any]:
    try:
        return jwt.decode(token, _jwt_secret(), algorithms=[JWT_ALGORITHM])
    except jwt.ExpiredSignatureError as exc:
        raise HTTPException(status_code=401, detail="Session expired") from exc
    except jwt.InvalidTokenError as exc:
        raise HTTPException(status_code=401, detail="Invalid session token") from exc


def extract_bearer_token(request: Request) -> Optional[str]:
    auth = request.headers.get("Authorization") or ""
    if auth.lower().startswith("bearer "):
        return auth[7:].strip() or None
    return None


async def build_session_payload(
    bot_db,
    prop_user: dict[str, Any] | None,
    google_claims: dict[str, Any],
) -> dict[str, Any]:
    prop_user = prop_user or {}
    email = normalize_email(prop_user.get("email") or google_claims.get("email"))
    superadmin = await is_superadmin(bot_db, email)
    if superadmin:
        component_ids = list(ALL_COMPONENT_IDS)
    else:
        component_ids = await get_user_component_ids(bot_db, email)

    name = (
        prop_user.get("displayName")
        or google_claims.get("name")
        or email
    )
    picture = prop_user.get("photoURL") or google_claims.get("picture") or ""

    token = create_session_token(
        email=email,
        name=name,
        picture=picture,
        is_superadmin_flag=superadmin,
    )
    return {
        "token": token,
        "user": {
            "email": email,
            "name": name,
            "picture": picture,
            "isSuperadmin": superadmin,
            "componentIds": component_ids,
        },
    }


async def login_with_google(bot_db, prop_db, id_token_str: str) -> dict[str, Any]:
    claims = verify_google_id_token(id_token_str)
    email = normalize_email(claims.get("email"))
    if not email:
        raise HTTPException(status_code=401, detail="Google account has no email")
    if not claims.get("email_verified", True):
        raise HTTPException(status_code=401, detail="Google email is not verified")

    # Ensure seeded superadmins exist even before first Access Control visit.
    await seed_superadmins(bot_db)

    prop_user = await find_prop_user(prop_db, email)
    superadmin = await is_superadmin(bot_db, email)

    # Normal users must be in Prop360 users. Superadmins may sign in without that.
    if not prop_user and not superadmin:
        raise HTTPException(
            status_code=403,
            detail="This Google account is not authorized for the console",
        )
    if prop_user and not _status_allows_login(prop_user) and not superadmin:
        raise HTTPException(status_code=403, detail="User account is not active")

    return await build_session_payload(bot_db, prop_user, claims)


async def load_current_user(bot_db, request: Request) -> dict[str, Any]:
    token = extract_bearer_token(request)
    if not token:
        raise HTTPException(status_code=401, detail="Authentication required")
    payload = decode_session_token(token)
    email = normalize_email(payload.get("email") or payload.get("sub"))
    if not email:
        raise HTTPException(status_code=401, detail="Invalid session token")

    superadmin = await is_superadmin(bot_db, email)
    if superadmin:
        component_ids = list(ALL_COMPONENT_IDS)
    else:
        component_ids = await get_user_component_ids(bot_db, email)

    return {
        "email": email,
        "name": payload.get("name") or email,
        "picture": payload.get("picture") or "",
        "isSuperadmin": superadmin,
        "componentIds": component_ids,
        "granted": set(component_ids),
    }


def catalog_response() -> dict[str, Any]:
    return {"groups": COMPONENT_CATALOG, "allIds": ALL_COMPONENT_IDS}
