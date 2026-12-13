"""HTTP client connecting the Streamlit frontend to the FastAPI backend."""

from __future__ import annotations

from typing import Any

import requests
import streamlit as st

from config.settings import API_BASE_URL


class BackendAPIError(RuntimeError):
    """Raised when the FastAPI backend returns an error or is unreachable."""


def _headers() -> dict[str, str]:
    token = st.session_state.get("auth_token")
    return {"Authorization": f"Bearer {token}"} if token else {}


def api_get(path: str, params: dict[str, Any] | None = None, timeout: int = 20) -> dict[str, Any]:
    """Perform authenticated GET request against FastAPI backend."""
    url = f"{API_BASE_URL}{path}"
    try:
        resp = requests.get(url, headers=_headers(), params=params, timeout=timeout)
    except requests.RequestException as exc:
        raise BackendAPIError(f"Cannot reach FastAPI backend at {API_BASE_URL}: {exc}") from exc

    if resp.status_code >= 400:
        detail = resp.json().get("detail", resp.text) if resp.content else resp.reason
        raise BackendAPIError(f"API error ({resp.status_code}): {detail}")
    return resp.json()


def api_post(path: str, payload: dict[str, Any], timeout: int = 25) -> dict[str, Any]:
    """Perform authenticated POST request against FastAPI backend."""
    url = f"{API_BASE_URL}{path}"
    try:
        resp = requests.post(url, headers=_headers(), json=payload, timeout=timeout)
    except requests.RequestException as exc:
        raise BackendAPIError(f"Cannot reach FastAPI backend at {API_BASE_URL}: {exc}") from exc

    if resp.status_code >= 400:
        detail = resp.json().get("detail", resp.text) if resp.content else resp.reason
        raise BackendAPIError(f"API error ({resp.status_code}): {detail}")
    return resp.json()


def api_patch(path: str, payload: dict[str, Any], timeout: int = 20) -> dict[str, Any]:
    """Perform authenticated PATCH request against FastAPI backend."""
    url = f"{API_BASE_URL}{path}"
    try:
        resp = requests.patch(url, headers=_headers(), json=payload, timeout=timeout)
    except requests.RequestException as exc:
        raise BackendAPIError(f"Cannot reach FastAPI backend at {API_BASE_URL}: {exc}") from exc

    if resp.status_code >= 400:
        detail = resp.json().get("detail", resp.text) if resp.content else resp.reason
        raise BackendAPIError(f"API error ({resp.status_code}): {detail}")
    return resp.json()
