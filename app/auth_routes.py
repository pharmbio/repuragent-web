'''Email verification and password reset, as plain HTTP pages.

These are the two flows that cannot live behind the sign-in: the user arrives from a link
in an email, with no session. They are served as standalone HTML by the same
FastAPI app as the rest of the site, in the same theme.
'''

from __future__ import annotations

from html import escape

from fastapi import APIRouter, Form
from fastapi.responses import HTMLResponse

from app.config import APP_TITLE, PASSWORD_MIN_LENGTH
from backend.auth.service import AuthService

AUTH_ROUTER = APIRouter()
_auth_service = AuthService()

def _page(title: str, body: str, *, status: int = 200) -> HTMLResponse:
    return HTMLResponse(
        "<!doctype html><html lang='en'><head><meta charset='utf-8'>"
        "<meta name='viewport' content='width=device-width, initial-scale=1'>"
        f"<title>{escape(title)} · {escape(APP_TITLE)}</title>"
        "<link rel='stylesheet' href='/static/css/app.css'></head><body>"
        "<header class='site-nav'><a class='brand' href='/'>"
        f"<img src='/static/img/logo.png' alt=''><span>{escape(APP_TITLE)}</span></a></header>"
        f"<main class='auth-card'><h1>{escape(title)}</h1>{body}</main></body></html>",
        status_code=status,
    )


def _message_page(title: str, message: str, *, ok: bool = True, status: int = 200) -> HTMLResponse:
    css_class = "form-message-ok" if ok else "form-message-bad"
    return _page(
        title,
        f"<p class='{css_class}'>{escape(message)}</p><p><a href='/'>Return to {escape(APP_TITLE)}</a></p>",
        status=status,
    )


def _reset_form(token: str, message: str = "", *, ok: bool = False) -> HTMLResponse:
    notice = f"<p class='{'form-message-ok' if ok else 'form-message-bad'}'>{escape(message)}</p>" if message else ""
    if ok and not token:
        # Password changed: offering the form again would invite a second attempt
        # with a token that has already been consumed.
        return _page("Password updated", notice + f"<p><a href='/'>Sign in to {escape(APP_TITLE)}</a></p>")
    return _page(
        "Choose a new password",
        notice
        + f"<p>Pick a password of at least {PASSWORD_MIN_LENGTH} characters, with both letters and numbers.</p>"
        + "<form method='post' action='/reset-password'>"
        + f"<input type='hidden' name='token' value='{escape(token, quote=True)}' />"
        + "<div class='field'><label for='password'>New password</label>"
        + "<input class='input' id='password' name='password' type='password' required autocomplete='new-password' /></div>"
        + "<div class='field'><label for='confirm'>Confirm password</label>"
        + "<input class='input' id='confirm' name='confirm' type='password' required autocomplete='new-password' /></div>"
        + "<button class='btn btn-primary btn-block' type='submit'>Update password</button>"
        + "</form>",
    )


def _validate_password_strength(password: str) -> None:
    if len(password) < PASSWORD_MIN_LENGTH:
        raise ValueError(f"Password must be at least {PASSWORD_MIN_LENGTH} characters long")
    if password.isdigit() or password.isalpha():
        raise ValueError("Password must include both letters and numbers")


@AUTH_ROUTER.get("/verify", response_class=HTMLResponse)
async def verify_email_route(token: str = ""):
    if not token:
        return _message_page("Verification", "This link is missing its token.", ok=False, status=400)
    user_id = await _auth_service.verify_email(token)
    if not user_id:
        return _message_page(
            "Verification",
            "This link is invalid or has expired. Request a new one by signing in.",
            ok=False,
            status=400,
        )
    return _message_page("Verification", "Email verified. You can sign in now.")


@AUTH_ROUTER.get("/reset-password", response_class=HTMLResponse)
async def reset_form(token: str = ""):
    if not token:
        return _message_page("Reset password", "This link is missing its token.", ok=False, status=400)
    return _reset_form(token)


@AUTH_ROUTER.post("/reset-password", response_class=HTMLResponse)
async def reset_submit(
    token: str = Form(...),
    password: str = Form(...),
    confirm: str = Form(...),
):
    if password != confirm:
        return _reset_form(token, "The two passwords do not match.")
    try:
        _validate_password_strength(password)
    except ValueError as exc:
        return _reset_form(token, str(exc))
    if not await _auth_service.reset_password(token, password):
        return _reset_form(token, "This reset link is invalid or has expired.")
    return _reset_form("", "Password updated.", ok=True)


__all__ = ["AUTH_ROUTER"]
