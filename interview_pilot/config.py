"""Configuration: wires the OpenAI Agents SDK to Yandex AI Studio."""
from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv
from openai import AsyncOpenAI

from agents import (
    Model,
    OpenAIChatCompletionsModel,
    OpenAIResponsesModel,
    set_default_openai_client,
    set_default_openai_api,
    set_tracing_disabled,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = Path(__file__).resolve().parent / "data"

load_dotenv(PROJECT_ROOT / ".env")

YANDEX_API_KEY = os.environ["api_key"]
YANDEX_FOLDER_ID = os.environ["folder_id"]
YANDEX_BASE_URL = os.environ.get("YANDEX_BASE_URL", "https://ai.api.cloud.yandex.net/v1")
YANDEX_MODEL_ID = os.environ.get("YANDEX_MODEL_ID", "qwen3.6-35b-a3b")
# Responses API matches Yandex AI Studio's documented OpenAI-compatible endpoint.
AGENTS_API_MODE = os.environ.get("AGENTS_API_MODE", "responses")

MODEL_URI = f"gpt://{YANDEX_FOLDER_ID}/{YANDEX_MODEL_ID}"

_configured = False
_client: AsyncOpenAI | None = None


def configure_agents_sdk() -> None:
    """Point the Agents SDK at Yandex AI Studio instead of OpenAI."""
    global _configured, _client
    if _configured:
        return
    _client = AsyncOpenAI(
        api_key=YANDEX_API_KEY,
        project=YANDEX_FOLDER_ID,
        base_url=YANDEX_BASE_URL,
    )
    set_default_openai_client(_client)
    set_default_openai_api(AGENTS_API_MODE)
    # Tracing would try to upload run traces to OpenAI's dashboard using a
    # Yandex key, which only fails noisily - disable it.
    set_tracing_disabled(True)
    _configured = True


def MODEL() -> Model:
    """Yandex model wrapped as an explicit Model instance.

    Passed as a concrete object (not a bare string) because the Agents SDK's
    MultiProvider tries to parse any ``"prefix/model"`` string for a provider
    prefix, and Yandex's own ``gpt://<folder>/<model>`` URIs collide with
    that parsing (it sees ``gpt:`` as an unknown provider prefix).
    """
    configure_agents_sdk()
    assert _client is not None
    if AGENTS_API_MODE == "chat_completions":
        return OpenAIChatCompletionsModel(model=MODEL_URI, openai_client=_client)
    return OpenAIResponsesModel(model=MODEL_URI, openai_client=_client)
