"""Passwords, login tokens and roles, using the Python standard library."""
from __future__ import annotations

import hashlib
import hmac
import secrets
import time
from datetime import timedelta

from fastapi import Depends, HTTPException, Request
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from backend.models import AuditEvent, AuthToken, User, utc_now

ROLES = ("clinician", "viewer")
MIN_PASSWORD = 10
TOKEN_HOURS = 8
MAX_FAILURES, LOCK_SECONDS = 5, 300
bearer = HTTPBearer(auto_error=False)


def hash_password(password: str, salt: bytes | None = None) -> str:
    salt = salt or secrets.token_bytes(16)
    digest = hashlib.scrypt(password.encode(), salt=salt, n=2**14, r=8, p=1)
    return f"{salt.hex()}${digest.hex()}"


def check_password(password: str, stored: str) -> bool:
    salt = bytes.fromhex(stored.split("$")[0])
    return hmac.compare_digest(hash_password(password, salt), stored)


DUMMY_HASH = hash_password("unknown-user-placeholder")  # same work for unknown names


def _token_hash(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


def audit(session: Session, user_id: int | None, action: str, entity: str = "") -> None:
    session.add(AuditEvent(user_id=user_id, action=action, entity=entity[:80]))


class LoginGuard:
    """Blocks a username for a while after repeated failures (in memory)."""

    def __init__(self):
        self.failures: dict[str, list[float]] = {}

    def check(self, name: str) -> None:
        recent = [t for t in self.failures.get(name, []) if time.monotonic() - t < LOCK_SECONDS]
        self.failures[name] = recent
        if len(recent) >= MAX_FAILURES:
            raise HTTPException(429, "Too many failed logins. Try again later.")

    def failed(self, name: str) -> None:
        self.failures.setdefault(name, []).append(time.monotonic())


def login(session: Session, guard: LoginGuard, username: str, password: str) -> dict:
    guard.check(username)
    user = session.scalar(select(User).where(User.username == username))
    valid = check_password(password, user.password_hash if user else DUMMY_HASH)
    if not user or not valid:
        guard.failed(username)
        audit(session, user.id if user else None, "login_failed")
        session.commit()
        raise HTTPException(401, "Wrong username or password.")
    token = secrets.token_urlsafe(32)
    session.execute(delete(AuthToken).where(AuthToken.expires_at < utc_now()))
    session.add(AuthToken(token_hash=_token_hash(token), user_id=user.id,
                          expires_at=utc_now() + timedelta(hours=TOKEN_HOURS)))
    audit(session, user.id, "login")
    session.commit()
    return {"access_token": token, "token_type": "bearer",
            "username": user.username, "role": user.role}


def logout(session: Session, token: str) -> None:
    session.execute(delete(AuthToken).where(AuthToken.token_hash == _token_hash(token)))


def user_for_token(session: Session, token: str) -> User | None:
    row = session.get(AuthToken, _token_hash(token))
    if row is None or row.expires_at < utc_now():
        return None
    return session.get(User, row.user_id)


def get_session(request: Request):
    with request.app.state.sessions() as session:
        yield session


def current_user(
    credentials: HTTPAuthorizationCredentials | None = Depends(bearer),
    session: Session = Depends(get_session),
) -> User:
    user = user_for_token(session, credentials.credentials) if credentials else None
    if user is None:
        raise HTTPException(401, "Log in first.", headers={"WWW-Authenticate": "Bearer"})
    return user


def clinician(user: User = Depends(current_user)) -> User:
    if user.role != "clinician":
        raise HTTPException(403, "Only a clinician can do this.")
    return user