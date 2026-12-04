"""Authentication (JWT + salted PBKDF2 password hashes) and role-based access control."""
import base64
import hashlib
import hmac
import logging
import os
import re
import secrets
from datetime import datetime, timedelta, timezone
from typing import Callable, Optional

import jwt
from fastapi import Depends, HTTPException, status
from fastapi.security import OAuth2PasswordBearer
from sqlalchemy.orm import Session

from database import BASE_DIR, ROLES, User, get_db

logger = logging.getLogger("sales_api.security")

ALGORITHM = "HS256"
ACCESS_TOKEN_MINUTES = int(os.getenv("ACCESS_TOKEN_MINUTES", "120"))
PBKDF2_ITERATIONS = int(os.getenv("PBKDF2_ITERATIONS", "310000"))
EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")

# Role -> permissions. Permissions are checked by the API *and* the dashboard.
PERMISSIONS = {
    "analyst": {"read"},
    "manager": {"read", "write", "predict"},
    "admin": {"read", "write", "predict", "delete", "manage_users"},
}


def _load_secret_key() -> str:
    """SECRET_KEY env var wins; otherwise generate one once and persist it locally."""
    env = os.getenv("SECRET_KEY")
    if env:
        return env
    path = os.path.join(BASE_DIR, ".secret_key")
    try:
        if os.path.exists(path):
            with open(path, "r", encoding="utf-8") as fh:
                return fh.read().strip()
        key = secrets.token_hex(32)
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(key)
        os.chmod(path, 0o600)
        logger.warning("SECRET_KEY not set; generated a local key file. Set SECRET_KEY in production.")
        return key
    except OSError:
        logger.warning("SECRET_KEY not set and no writable key file; using an in-memory key.")
        return secrets.token_hex(32)


SECRET_KEY = _load_secret_key()
oauth2_scheme = OAuth2PasswordBearer(tokenUrl="/auth/login")


# ---------------------------------------------------------------- passwords
def hash_password(password: str) -> str:
    salt = secrets.token_bytes(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, PBKDF2_ITERATIONS)
    return "pbkdf2_sha256${}${}${}".format(
        PBKDF2_ITERATIONS,
        base64.b64encode(salt).decode(),
        base64.b64encode(digest).decode(),
    )


def verify_password(password: str, stored: str) -> bool:
    try:
        scheme, iters, salt_b64, digest_b64 = stored.split("$")
        if scheme != "pbkdf2_sha256":
            return False
        digest = hashlib.pbkdf2_hmac(
            "sha256", password.encode("utf-8"), base64.b64decode(salt_b64), int(iters)
        )
        return hmac.compare_digest(digest, base64.b64decode(digest_b64))
    except (ValueError, TypeError):
        return False


def validate_new_user(name: str, email: str, password: str) -> None:
    """Raise ValueError with a user-friendly message when input is not acceptable."""
    if not name or not name.strip():
        raise ValueError("Name is required.")
    if not EMAIL_RE.match(email or ""):
        raise ValueError("Enter a valid email address.")
    if len(password or "") < 8 or not re.search(r"[A-Za-z]", password) or not re.search(r"\d", password):
        raise ValueError("Password must be at least 8 characters and contain a letter and a digit.")


# --------------------------------------------------------------------- users
def get_user_by_email(db: Session, email: str) -> Optional[User]:
    return db.query(User).filter(User.email == (email or "").strip().lower()).first()


def create_user(db: Session, *, name: str, email: str, password: str, role: Optional[str] = None) -> User:
    """Create a user. The very first account becomes admin (bootstrap); others default to analyst."""
    email = (email or "").strip().lower()
    validate_new_user(name, email, password)
    if get_user_by_email(db, email):
        raise ValueError("An account with this email already exists.")
    if role is not None and role not in ROLES:
        raise ValueError(f"Role must be one of {ROLES}.")
    is_first = db.query(User).count() == 0
    user = User(
        name=name.strip(),
        email=email,
        password_hash=hash_password(password),
        role="admin" if is_first else (role or "analyst"),
    )
    db.add(user)
    db.commit()
    db.refresh(user)
    return user


def authenticate_user(db: Session, email: str, password: str) -> Optional[User]:
    user = get_user_by_email(db, email)
    if user is None:
        # burn comparable time so response time does not reveal whether the email exists
        verify_password(password, hash_password("dummy-password-1"))
        return None
    if not user.is_active or not verify_password(password, user.password_hash):
        return None
    return user


def has_permission(user: User, permission: str) -> bool:
    return permission in PERMISSIONS.get(user.role, set())


# ---------------------------------------------------------------------- JWT
def create_access_token(user: User) -> str:
    now = datetime.now(timezone.utc)
    payload = {
        "sub": str(user.id),
        "role": user.role,
        "iat": now,
        "exp": now + timedelta(minutes=ACCESS_TOKEN_MINUTES),
    }
    return jwt.encode(payload, SECRET_KEY, algorithm=ALGORITHM)


def get_current_user(token: str = Depends(oauth2_scheme), db: Session = Depends(get_db)) -> User:
    credentials_error = HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Invalid or expired token",
        headers={"WWW-Authenticate": "Bearer"},
    )
    try:
        payload = jwt.decode(token, SECRET_KEY, algorithms=[ALGORITHM])
        user_id = int(payload["sub"])
    except (jwt.PyJWTError, KeyError, ValueError):
        raise credentials_error
    user = db.get(User, user_id)
    if user is None or not user.is_active:
        raise credentials_error
    return user  # role is read from the DB, so role changes apply immediately


def require_permission(permission: str) -> Callable:
    """Dependency factory: 403 unless the current user's role grants ``permission``."""

    def checker(user: User = Depends(get_current_user)) -> User:
        if not has_permission(user, permission):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=f"Role '{user.role}' is not allowed to perform this action ({permission}).",
            )
        return user

    return checker
