"""Sign-in with Microsoft (OpenID Connect) and who-did-what for the audit log.

Off unless Settings.oidc_client_id is set, so the local single-user app and the
tests behave as before. When on:

- every page and API call needs a signed-in session; pages send the browser to
  /auth/login, API calls answer 401;
- /auth/login sends the browser to Microsoft (authorization code flow with
  PKCE, state and nonce); /auth/callback checks the signed ID token Microsoft
  returns and keeps only name, email and object ID in a signed session cookie.
  The app never sees a password;
- `current_user` holds the signed-in person for the length of each request, so
  audit entries and reviewer decisions record who made them.

Roles (analyst, manager, admin) are not built yet: anyone the organization's
Microsoft directory lets sign in to the app can use all of it. Limit who that
is in Microsoft Entra ("Assignment required" on the app's enterprise app).
"""

import contextvars
import html
import secrets
import time
from urllib.parse import quote, urlencode

from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse
from starlette.requests import Request

current_user = contextvars.ContextVar("current_user", default=None)

MICROSOFT_METADATA = "https://login.microsoftonline.com/{tenant}/v2.0/.well-known/openid-configuration"
OPEN_PATHS = ("/auth/",)


def enabled(settings):
    return bool(settings.oidc_client_id)


def actor(default):
    """Who is acting in this request: the signed-in email, or `default`."""
    user = current_user.get()
    return user["email"] if user else default


def actor_name(default):
    user = current_user.get()
    return user["name"] if user else default


def safe_next(target):
    # Only paths on this site, never "//other.host" or "https://...".
    if not target or not target.startswith("/") or target.startswith("//") or "\\" in target:
        return "/"
    return target


def page(title, message, link=None, status=200):
    body = f"<h1>{html.escape(title)}</h1><p>{html.escape(message)}</p>"
    if link:
        body += f'<p><a href="{html.escape(link[1])}">{html.escape(link[0])}</a></p>'
    return HTMLResponse(
        "<!doctype html><html lang='en'><head><meta charset='utf-8'><title>MIDAS</title>"
        "<style>body{font-family:system-ui,sans-serif;max-width:32rem;margin:15vh auto;padding:0 1rem;color:#1f2937}"
        "a{color:#1d4ed8}</style></head><body>" + body + "</body></html>",
        status_code=status,
    )


def setup(app, settings, transport=None):
    """Add sign-in to `app`. Call after the app's own HTTP middleware is added,
    so the session middleware wraps it. `transport` is for tests only."""
    if not enabled(settings):
        return None
    # Imported here so the packages are only needed when sign-in is on.
    from authlib.integrations.starlette_client import OAuth
    from starlette.middleware.sessions import SessionMiddleware

    if not settings.oidc_metadata_url and not settings.oidc_tenant:
        raise RuntimeError("Sign-in needs MIDAS_OIDC_TENANT (the Microsoft Entra tenant ID).")
    if not settings.oidc_client_secret:
        raise RuntimeError("Sign-in needs MIDAS_OIDC_CLIENT_SECRET.")
    metadata_url = settings.oidc_metadata_url or MICROSOFT_METADATA.format(tenant=settings.oidc_tenant)
    base_url = settings.auth_base_url.rstrip("/")

    client_kwargs = {"scope": "openid profile email", "code_challenge_method": "S256"}
    if transport is not None:
        client_kwargs["transport"] = transport
    oauth = OAuth()
    oauth.register(
        "microsoft",
        client_id=settings.oidc_client_id,
        client_secret=settings.oidc_client_secret,
        server_metadata_url=metadata_url,
        client_kwargs=client_kwargs,
    )
    provider = oauth.microsoft

    app.add_middleware(
        SessionMiddleware,
        secret_key=settings.session_secret or secrets.token_urlsafe(32),
        session_cookie="midas_session",
        max_age=settings.session_hours * 3600,
        same_site="lax",
        https_only=base_url.startswith("https://"),
    )

    def here(request):
        return base_url or str(request.base_url).rstrip("/")

    def audit(action, subject, who):
        try:
            app.state.db.audit(action, subject, actor=who)
        except Exception:
            pass  # never block sign-in or sign-out on the log

    @app.get("/auth/login", include_in_schema=False)
    async def login(request: Request, next: str = "/"):
        target = safe_next(next)
        # Sign in on the one address Microsoft knows, or the session that
        # carries the sign-in state would be on a different host.
        if base_url and str(request.base_url).rstrip("/") != base_url:
            return RedirectResponse(f"{base_url}/auth/login?next={quote(target)}")
        request.session["next"] = target
        return await provider.authorize_redirect(request, here(request) + "/auth/callback")

    @app.get("/auth/callback", include_in_schema=False)
    async def callback(request: Request):
        retry = ("Try again", "/auth/login")
        if request.query_params.get("error"):
            # Microsoft's own message, e.g. the user is not assigned to the app.
            return page("Sign-in did not finish",
                        request.query_params.get("error_description") or "Microsoft did not sign you in.",
                        retry, 401)
        try:
            token = await provider.authorize_access_token(request)
        except Exception:  # OAuthError, or an ID token that fails a check (signature, nonce, issuer...)
            return page("Sign-in did not finish", "The sign-in could not be checked. Please try again.", retry, 400)
        claims = token.get("userinfo") or {}
        email = claims.get("email") or claims.get("preferred_username") or claims.get("upn") or ""
        if not email:
            return page("Sign-in did not finish", "Your Microsoft account did not share an email address.", retry, 403)
        target = safe_next(request.session.get("next"))
        request.session.clear()
        request.session["user"] = dict(
            name=claims.get("name") or email,
            email=email,
            id=claims.get("oid") or claims.get("sub"),
            signed_in_at=int(time.time()),
        )
        audit("user.signed_in", "session", email)
        return RedirectResponse(target)

    @app.get("/auth/logout", include_in_schema=False)
    async def logout(request: Request):
        user = request.session.get("user")
        request.session.clear()
        if user:
            audit("user.signed_out", "session", user["email"])
        signed_out = here(request) + "/auth/signed-out"
        try:
            end = (await provider.load_server_metadata()).get("end_session_endpoint")
        except Exception:
            end = None
        # Also end the Microsoft session, or "Sign in" would let them straight back in.
        if end:
            return RedirectResponse(end + "?" + urlencode({"post_logout_redirect_uri": signed_out}))
        return RedirectResponse(signed_out)

    @app.get("/auth/signed-out", include_in_schema=False)
    async def signed_out():
        return page("You are signed out", "Close this tab, or sign in again.", ("Sign in", "/auth/login"))

    return provider


def gate(request, settings):
    """None if the request may go on (and sets `current_user`); otherwise the
    response to send instead: 401 for API calls, a redirect to sign in for pages."""
    if not enabled(settings) or request.url.path.startswith(OPEN_PATHS):
        return None
    user = request.session.get("user")
    if user and time.time() - user.get("signed_in_at", 0) < settings.session_hours * 3600:
        current_user.set(user)
        return None
    if request.url.path.startswith("/api/"):
        return JSONResponse({"detail": "Sign in required"}, status_code=401)
    target = request.url.path + (("?" + request.url.query) if request.url.query else "")
    return RedirectResponse("/auth/login?next=" + quote(safe_next(target)))
