#!/usr/bin/env python3
"""Anonymous Supabase session handling for the Songscription viewer API.

The songscription.ai front-end signs every visitor into Supabase anonymously
(public anon key, /auth/v1/signup) and ships the session cookie
sb-<ref>-auth-token on its /api calls. We do exactly the same server-side,
persist the session and transparently refresh it before expiry.
"""

import base64
import hashlib
import json
import os
import secrets
import time
import urllib.request
import urllib.error
from urllib.parse import quote, unquote

SUPABASE_URL = "https://idyyvscbgssdnwfqaufc.supabase.co"
# Public (anon) key, exactly as shipped in the site's JS bundle.
ANON_KEY = "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJpc3MiOiJzdXBhYmFzZSIsInJlZiI6ImlkeXl2c2NiZ3NzZG53ZnFhdWZjIiwicm9sZSI6ImFub24iLCJpYXQiOjE3MzM0Mzk0MjEsImV4cCI6MjA0OTAxNTQyMX0.WjI-nqJYvW6k69xy0lhg1Q9f8AoEPaLKaSrBjVPcWmc"

SESSION_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "session.json")
COOKIE_NAME = "sb-idyyvscbgssdnwfqaufc-auth-token"
REFRESH_MARGIN_S = 300


def _post(path, payload):
    req = urllib.request.Request(
        SUPABASE_URL + path,
        data=json.dumps(payload).encode(),
        headers={"apikey": ANON_KEY, "authorization": "Bearer " + ANON_KEY,
                 "content-type": "application/json", "User-Agent": "Mozilla/5.0"},
        method="POST")
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.loads(r.read())


def _load():
    try:
        with open(SESSION_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def _save(sess):
    if sess and "expires_at" not in sess and "expires_in" in sess:
        sess["expires_at"] = int(time.time()) + int(sess["expires_in"])
    tmp = SESSION_FILE + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(sess, f)
    os.replace(tmp, SESSION_FILE)


def _is_logged_in(sess):
    if not isinstance(sess, dict) or not sess.get("access_token"):
        return False
    user = sess.get("user") or {}
    if user.get("is_anonymous"):
        return False
    return bool(user.get("email") or user.get("phone") or user.get("app_metadata", {}).get("provider") not in (None, "anonymous"))


def session_info():
    """Public auth status for the UI (never exposes tokens)."""
    global _session
    with _lock:
        if _session is None:
            _session = _load()
        s = _session
    logged = _is_logged_in(s)
    user = (s or {}).get("user") or {}
    return {
        "loggedIn": logged,
        "email": user.get("email") if logged else None,
        "isAnonymous": not logged,
    }


def _extract_error(e, fallback):
    try:
        body = json.loads(e.read().decode("utf-8", "replace"))
        return body.get("msg") or body.get("error_description") or body.get("error") or fallback
    except Exception:
        return fallback


def login_password(email: str, password: str):
    """Sign in with a Songscription (Supabase) email + password."""
    global _session
    email = (email or "").strip()
    if not email or not password:
        raise ValueError("Please enter both email and password.")
    try:
        sess = _post("/auth/v1/token?grant_type=password",
                     {"email": email, "password": password})
    except urllib.error.HTTPError as e:
        raise ValueError(_extract_error(e, "Invalid login credentials.")) from e
    with _lock:
        _session = sess
        _save(_session)
    return session_info()


def send_otp(email: str):
    """Send a one-time login code / magic link to the user's email."""
    email = (email or "").strip()
    if not email:
        raise ValueError("Please enter your email address.")
    try:
        _post("/auth/v1/otp", {"email": email, "create_user": False})
    except urllib.error.HTTPError as e:
        raise ValueError(_extract_error(e, "Failed to send login code.")) from e
    return {"sent": True, "email": email}


def verify_otp(email: str, token: str):
    """Verify a 6-digit email OTP code and save the resulting session."""
    global _session
    email = (email or "").strip()
    token = (token or "").strip()
    if not email or not token:
        raise ValueError("Please enter both email and verification code.")
    try:
        sess = _post("/auth/v1/verify", {"email": email, "token": token, "type": "email"})
    except urllib.error.HTTPError as e:
        raise ValueError(_extract_error(e, "Invalid or expired verification code.")) from e
    with _lock:
        _session = sess
        _save(_session)
    return session_info()


_pkce_verifier = None


def oauth_url(provider: str, redirect_to: str) -> str:
    """Build a Supabase OAuth (Google / Apple) authorization URL with PKCE."""
    global _pkce_verifier
    if provider not in ("google", "apple"):
        raise ValueError("Unsupported OAuth provider.")
    verifier = secrets.token_urlsafe(48)
    digest = hashlib.sha256(verifier.encode("ascii")).digest()
    challenge = base64.urlsafe_b64encode(digest).decode("ascii").rstrip("=")
    with _lock:
        _pkce_verifier = verifier
    return (
        f"{SUPABASE_URL}/auth/v1/authorize"
        f"?provider={quote(provider)}"
        f"&redirect_to={quote(redirect_to, safe='')}"
        f"&code_challenge={quote(challenge, safe='')}"
        f"&code_challenge_method=s256"
    )


def exchange_pkce(code: str):
    """Exchange a Supabase OAuth PKCE authorization code for a session."""
    global _session, _pkce_verifier
    code = (code or "").strip()
    if not code:
        raise ValueError("Missing authorization code.")
    with _lock:
        verifier = _pkce_verifier
    if not verifier:
        raise ValueError("OAuth session expired. Please try signing in again.")
    try:
        sess = _post("/auth/v1/token?grant_type=pkce",
                     {"auth_code": code, "code_verifier": verifier})
    except urllib.error.HTTPError as e:
        raise ValueError(_extract_error(e, "OAuth sign-in failed.")) from e
    with _lock:
        _pkce_verifier = None
        _session = sess
        _save(_session)
    return session_info()


def login_tokens(access_token: str, refresh_token: str = ""):
    """Accept tokens returned via OAuth callback hash fragment."""
    global _session
    refresh_token = (refresh_token or "").strip()
    access_token = (access_token or "").strip()
    if refresh_token:
        try:
            sess = _post("/auth/v1/token?grant_type=refresh_token",
                         {"refresh_token": refresh_token})
            with _lock:
                _session = sess
                _save(_session)
            return session_info()
        except urllib.error.HTTPError:
            pass
    if not access_token:
        raise ValueError("Missing access token from OAuth callback.")
    req = urllib.request.Request(
        SUPABASE_URL + "/auth/v1/user",
        headers={"apikey": ANON_KEY, "authorization": "Bearer " + access_token,
                 "User-Agent": "Mozilla/5.0"},
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            user = json.loads(r.read())
    except urllib.error.HTTPError as e:
        raise ValueError(_extract_error(e, "Invalid access token.")) from e
    sess = {
        "access_token": access_token,
        "refresh_token": refresh_token,
        "token_type": "bearer",
        "expires_in": 3600,
        "user": user,
    }
    with _lock:
        _session = sess
        _save(_session)
    return session_info()


def login_cookie(raw_value: str):
    """Sign in by pasting the browser's sb-*-auth-token cookie value, JSON session, or refresh_token."""
    global _session
    val = (raw_value or "").strip()
    if not val:
        raise ValueError("Please paste a cookie value or refresh token.")
    if "=" in val and val.split("=", 1)[0].strip().startswith("sb-"):
        val = val.split("=", 1)[1].strip()
    val = val.strip('"').strip("'")
    if "%" in val:
        val = unquote(val)

    parsed = None
    if val.startswith("base64-"):
        b64 = val[len("base64-"):]
        b64 += "=" * (-len(b64) % 4)
        try:
            parsed = json.loads(base64.b64decode(b64).decode("utf-8"))
        except Exception as e:
            raise ValueError("Could not decode base64 cookie.") from e
    elif val.startswith("{"):
        try:
            parsed = json.loads(val)
        except Exception as e:
            raise ValueError("Invalid JSON session object.") from e

    refresh_tok = parsed.get("refresh_token") if isinstance(parsed, dict) else val
    if refresh_tok:
        try:
            sess = _post("/auth/v1/token?grant_type=refresh_token",
                         {"refresh_token": refresh_tok})
        except urllib.error.HTTPError as e:
            if isinstance(parsed, dict) and parsed.get("access_token"):
                sess = parsed
            else:
                raise ValueError("Invalid or expired token/cookie.") from e
    elif isinstance(parsed, dict) and parsed.get("access_token"):
        sess = parsed
    else:
        raise ValueError("Cookie is missing both access_token and refresh_token.")

    with _lock:
        _session = sess
        _save(_session)
    return session_info()


def logout():
    """Clear the saved session (reverts to anonymous mode)."""
    global _session
    with _lock:
        _session = None
        try:
            if os.path.exists(SESSION_FILE):
                os.remove(SESSION_FILE)
        except OSError:
            pass
    return session_info()


_session = None
_lock = __import__("threading").Lock()


def get_session(force_refresh=False):
    """Return a fresh-enough Supabase session dict (creates one if needed)."""
    global _session
    with _lock:
        if _session is None:
            _session = _load()
        now = time.time()
        exp = (_session or {}).get("expires_at", 0)
        needs = force_refresh or (not _session) or (exp - now < REFRESH_MARGIN_S)
        if not needs:
            return _session
        if _session and _session.get("refresh_token"):
            try:
                _session = _post("/auth/v1/token?grant_type=refresh_token",
                                 {"refresh_token": _session["refresh_token"]})
                _save(_session)
                return _session
            except urllib.error.HTTPError:
                pass  # stale refresh token -> fall through to fresh signup
        _session = _post("/auth/v1/signup", {})
        _save(_session)
        return _session


def cookie_value():
    """Replicate the exact sb-* auth cookie format the site itself uses."""
    s = get_session()
    blob = {k: s.get(k) for k in ("access_token", "token_type", "expires_in",
                                  "expires_at", "refresh_token", "user")}
    raw = json.dumps(blob, separators=(",", ":")).encode()
    return "base64-" + base64.b64encode(raw).decode()


def auth_headers(extra=None):
    h = {"Cookie": f"{COOKIE_NAME}={cookie_value()}"}
    h.update(extra or {})
    return h
