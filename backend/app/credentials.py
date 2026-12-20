"""Encrypted storage for the download sites' tokens (Civitai, Hugging Face).

These tokens are entered once, in the dashboard's Tokens dialog. The NAS uses the Hugging Face token for
its own read-only file listings and hands the matching token to the PC's agent with each download job,
so no PC needs its own copy.
"""
import base64
import hashlib
import os
import secrets
from pathlib import Path

from cryptography.fernet import Fernet, InvalidToken
from fastapi import HTTPException

PROVIDERS = ("civitai", "huggingface")
KEY_FILE = "credential.key"


def _key_file(db):
    """The generated key lives next to the database, readable only by the container's user."""
    path = next((row[2] for row in db.execute("PRAGMA database_list") if row[1] == "main"), "")
    if not path:
        raise HTTPException(503, "Set MODELHARBOR_CREDENTIAL_KEY on the NAS (32+ random characters)")
    key_path = Path(path).parent / KEY_FILE
    try:
        fd = os.open(key_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    except FileExistsError:
        return key_path.read_text(encoding="utf-8").strip()
    with os.fdopen(fd, "w", encoding="utf-8") as handle:
        key = secrets.token_urlsafe(48)
        handle.write(key)
    return key


def cipher(db):
    # MODELHARBOR_CREDENTIAL_KEY wins when set (setups from before the key file); otherwise the NAS makes
    # its own key the first time a token is saved, so saving a token needs no extra setup.
    key = os.environ.get("MODELHARBOR_CREDENTIAL_KEY", "")
    if not key:
        key = _key_file(db)
    if len(key) < 32:
        raise HTTPException(503, "MODELHARBOR_CREDENTIAL_KEY must be 32+ random characters")
    return Fernet(base64.urlsafe_b64encode(hashlib.sha256(key.encode()).digest()))


def ensure_tables(db):
    db.execute("CREATE TABLE IF NOT EXISTS provider_credentials (provider TEXT PRIMARY KEY, secret BLOB NOT NULL)")


def _check(provider):
    if provider not in PROVIDERS:
        raise HTTPException(404, "Unknown provider")


def configured(db, provider="civitai"):
    _check(provider)
    return bool(db.execute("SELECT 1 FROM provider_credentials WHERE provider=?", (provider,)).fetchone())


def set_token(db, token, provider="civitai"):
    _check(provider)
    if not token.strip():
        raise HTTPException(422, "Empty token")
    db.execute("INSERT INTO provider_credentials VALUES (?,?) ON CONFLICT(provider) DO UPDATE SET secret=excluded.secret",
               (provider, cipher(db).encrypt(token.strip().encode())))


def delete_token(db, provider="civitai"):
    _check(provider)
    db.execute("DELETE FROM provider_credentials WHERE provider=?", (provider,))


def get_token(db, provider="civitai"):
    _check(provider)
    row = db.execute("SELECT secret FROM provider_credentials WHERE provider=?", (provider,)).fetchone()
    if not row:
        return None
    try:
        return cipher(db).decrypt(row[0]).decode()
    except InvalidToken as exc:
        raise HTTPException(503, "The NAS's credential key changed: enter the token again in the dashboard's Tokens") from exc
