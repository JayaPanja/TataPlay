"""
Reliable chat-completion client for the TataPlay support Copilot.

By default, requests are sent to the supplied offline mock_llm module.
Set LLM_MODE=live and OPENROUTER_API_KEY to use the configured live endpoint.
"""

import logging
import os
import sys
import time
from pathlib import Path
from typing import Any

# Support the common project layout: mock_llm.py in the TataPlay root,
# with this client saved under src/.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import mock_llm

BASE_DELAY = 0.05
MODEL = "openai/gpt-4o-mini"
DEFAULT_LIVE_URL = "https://openrouter.ai/api/v1/chat/completions"
MAX_RETRIES = 3

logger = logging.getLogger(__name__)


class LLMClientError(RuntimeError):
    """Raised when the chat-completion service returns an unsuccessful status."""


def _get_configuration() -> tuple[str, str, str]:
    """Return the configured mode, endpoint URL and bearer token.

    Offline mode uses a non-secret placeholder accepted by mock_llm. Live mode
    requires OPENROUTER_API_KEY and optionally accepts LLM_API_URL.
    """
    mode = os.getenv("LLM_MODE", "mock").strip().lower()

    if mode not in {"mock", "live"}:
        raise ValueError("LLM_MODE must be either 'mock' or 'live'.")

    if mode == "live":
        token = os.getenv("OPENROUTER_API_KEY", "").strip()
        if not token:
            raise LLMClientError(
                "LLM_MODE=live requires the OPENROUTER_API_KEY environment variable."
            )
        url = os.getenv("LLM_API_URL", DEFAULT_LIVE_URL).strip()
        return mode, url, token

    # mock_llm accepts any non-empty bearer text; this is not a real API key.
    token = os.getenv("LLM_API_KEY", "offline-placeholder").strip()
    if not token:
        raise LLMClientError(
            "Mock mode requires a non-empty LLM_API_KEY or its offline default."
        )
    return mode, mock_llm.URL, token


def _send_request(mode: str, url: str, headers: dict[str, str],
                  payload: dict[str, Any]):
    """Send one request through the offline mock or configured live HTTP client."""
    if mode == "mock":
        return mock_llm.post(url, headers=headers, json=payload)

    try:
        import requests
    except ImportError as exc:
        raise LLMClientError(
            "Live mode requires the 'requests' package. Install it with pip."
        ) from exc

    return requests.post(url, headers=headers, json=payload, timeout=30)


def call_llm(messages, temperature=0.0, max_tokens=300):
    """Call the chat-completion API and return assistant text on HTTP 200.

    Only HTTP 429 responses are retried. There are at most three retries,
    with delays of BASE_DELAY, BASE_DELAY*2 and BASE_DELAY*4. Other non-200
    statuses raise LLMClientError immediately. A truncated response is
    returned as text and logged when finish_reason is 'length'.
    """
    if not isinstance(messages, list) or not messages:
        raise ValueError("messages must be a non-empty list of chat messages.")

    mode, url, token = _get_configuration()
    headers = {
        "Authorization": f"Bearer {token}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": MODEL,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }

    for attempt in range(MAX_RETRIES + 1):
        response = _send_request(mode, url, headers, payload)

        if response.status_code == 200:
            body = response.json()
            try:
                choice = body["choices"][0]
                content = choice["message"]["content"]
                finish_reason = choice.get("finish_reason")
            except (KeyError, IndexError, TypeError) as exc:
                raise LLMClientError(
                    "The chat API returned HTTP 200 but an unexpected response format."
                ) from exc

            if finish_reason == "length":
                logger.warning(
                    "The model response reached max_tokens=%s and may be truncated.",
                    max_tokens,
                )
            return content

        if response.status_code == 429:
            if attempt >= MAX_RETRIES:
                raise LLMClientError(
                    f"Chat API rate limit persisted after {MAX_RETRIES} retries "
                    f"(HTTP 429): {response.text}"
                )
            delay = BASE_DELAY * (2 ** attempt)
            logger.warning(
                "Chat API returned HTTP 429; retry %s/%s in %.2f seconds.",
                attempt + 1,
                MAX_RETRIES,
                delay,
            )
            time.sleep(delay)
            continue

        # In particular, 400, 401 and 404 are not retried.
        raise LLMClientError(
            f"Chat API request failed with HTTP {response.status_code}: "
            f"{response.text}"
        )

    # Defensive guard; the loop either returns or raises.
    raise LLMClientError("Chat API request ended unexpectedly.")
