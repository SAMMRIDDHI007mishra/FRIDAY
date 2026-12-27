"""Request guard and input validation for the local workstation API.

The server has no login: anything that can reach it can read memories and drive hardware. These checks
stop the realistic remote attack, which is a web page the user happens to open talking to localhost.
"""

from __future__ import annotations

import ipaddress
from typing import Any
from urllib.parse import urlsplit

from flask import Flask, jsonify, request
from werkzeug.exceptions import HTTPException

MAX_UPLOAD_BYTES = 25 * 1024 * 1024


class ApiError(ValueError):
    """A problem with the request that is safe to show to the user."""

    def __init__(self, message: str, status: int = 400) -> None:
        super().__init__(message)
        self.status = status


def _is_trusted_host(hostname: str | None, extra: frozenset[str]) -> bool:
    if not hostname:
        return False
    name = hostname.lower().rstrip(".")
    if name == "localhost" or name in extra:
        return True
    try:
        # DNS rebinding needs a domain name, so a literal IP address is safe to accept.
        ipaddress.ip_address(name)
        return True
    except ValueError:
        return False


def _hostname(netloc: str) -> str | None:
    try:
        return urlsplit(f"//{netloc}").hostname
    except ValueError:
        return None


def install_request_guard(app: Flask, allowed_hosts: tuple[str, ...] = ()) -> None:
    """Reject requests from other sites, and return JSON errors for every API route."""
    extra = frozenset(h.lower() for h in allowed_hosts if h)
    app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_BYTES

    @app.before_request
    def _guard():
        if not _is_trusted_host(_hostname(request.host), extra):
            return jsonify({"error": "Unrecognized host."}), 403
        if not request.path.startswith("/api/"):
            return None
        origin = request.headers.get("Origin")
        if origin is not None and urlsplit(origin).netloc != request.host:
            return jsonify({"error": "Cross-site request blocked."}), 403
        if request.headers.get("Sec-Fetch-Site", "same-origin") not in ("same-origin", "none"):
            return jsonify({"error": "Cross-site request blocked."}), 403
        return None

    @app.after_request
    def _headers(response):
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "DENY")
        response.headers.setdefault("Referrer-Policy", "no-referrer")
        response.headers.setdefault(
            "Content-Security-Policy",
            "default-src 'self'; img-src 'self' data: blob:; style-src 'self' 'unsafe-inline'; "
            "frame-ancestors 'none'; base-uri 'none'; form-action 'self'",
        )
        return response

    @app.errorhandler(ApiError)
    def _api_error(exc: ApiError):
        return jsonify({"error": str(exc)}), exc.status

    @app.errorhandler(HTTPException)
    def _http_error(exc: HTTPException):
        if request.path.startswith("/api/"):
            return jsonify({"error": exc.description or exc.name}), exc.code or 500
        return exc

    @app.errorhandler(Exception)
    def _unexpected(exc: Exception):
        app.logger.exception("Unhandled error on %s", request.path)
        return jsonify({"error": "Something went wrong in FRIDAY. Check the terminal for details."}), 500


def json_body() -> dict[str, Any]:
    """Return the request's JSON object ({} when there is no body)."""
    payload = request.get_json(silent=True)
    if payload is None:
        return {}
    if not isinstance(payload, dict):
        raise ApiError("Expected a JSON object.")
    return payload


def number(payload: dict[str, Any], key: str, default: Any = None, *, kind: type = int, low: float | None = None, high: float | None = None):
    """Read a finite number from a payload, clamped to [low, high]."""
    raw = payload.get(key)
    if raw is None or raw == "":
        return default
    try:
        value = float(raw)
        if value != value or value in (float("inf"), float("-inf")):
            raise ValueError
    except (TypeError, ValueError):
        raise ApiError(f"'{key}' must be a number.") from None
    if low is not None:
        value = max(low, value)
    if high is not None:
        value = min(high, value)
    return kind(value)
