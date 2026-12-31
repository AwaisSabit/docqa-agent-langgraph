"""Choosing a chat model from environment variables only.

No key is ever read from a file in this repository, and no key is required:
with no environment variable set the agent uses a built-in mock model, which
is how the test suite and the seeded demo run. To use a real model, set one
of the free-tier keys below in your shell and install that provider's small
optional package (see the README for the free signup links).

Provider packages are imported lazily, inside the branch that needs them,
so the core install works with none of them present.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Mapping

# Order matters: the first key found wins, so behaviour is predictable when
# several keys happen to be set.
PROVIDER_ENV_VARS = (
    ("gemini", "GOOGLE_API_KEY"),
    ("groq", "GROQ_API_KEY"),
    ("openrouter", "OPENROUTER_API_KEY"),
)

DEFAULT_MODELS = {
    "gemini": "gemini-2.5-flash",
    "groq": "llama-3.3-70b-versatile",
    "openrouter": "meta-llama/llama-3.3-70b-instruct:free",
    "mock": "extractive-mock",
}

INSTALL_HINTS = {
    "gemini": "pip install langchain-google-genai",
    "groq": "pip install langchain-groq",
    "openrouter": "pip install langchain-openai",
}

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"


@dataclass(frozen=True)
class ModelChoice:
    provider: str
    model_name: str
    env_var: str | None = None

    @property
    def is_mock(self) -> bool:
        return self.provider == "mock"

    def describe(self) -> str:
        if self.is_mock:
            return "built-in mock model (no API key set)"
        return f"{self.provider} model {self.model_name} via {self.env_var}"


def detect_provider(env: Mapping[str, str] | None = None) -> ModelChoice:
    """Decide which provider to use, without importing any provider package."""
    environ = os.environ if env is None else env
    override = (environ.get("DOCQA_MODEL") or "").strip()
    for provider, env_var in PROVIDER_ENV_VARS:
        if (environ.get(env_var) or "").strip():
            return ModelChoice(
                provider=provider,
                model_name=override or DEFAULT_MODELS[provider],
                env_var=env_var,
            )
    return ModelChoice(provider="mock", model_name=DEFAULT_MODELS["mock"])


def build_chat_model(env: Mapping[str, str] | None = None):
    """Build the chat model for the detected provider.

    Returns the mock model when no key is set. Raises a clear ``RuntimeError``
    naming the install command when a key is set but its optional package is
    missing, rather than failing with a bare import error.
    """
    environ = os.environ if env is None else env
    choice = detect_provider(environ)

    if choice.is_mock:
        from .mock_model import ExtractiveMockChatModel

        return ExtractiveMockChatModel()

    api_key = environ[choice.env_var]  # type: ignore[index]

    try:
        if choice.provider == "gemini":
            from langchain_google_genai import ChatGoogleGenerativeAI

            return ChatGoogleGenerativeAI(
                model=choice.model_name,
                google_api_key=api_key,
                temperature=0,
            )
        if choice.provider == "groq":
            from langchain_groq import ChatGroq

            return ChatGroq(model=choice.model_name, api_key=api_key, temperature=0)
        if choice.provider == "openrouter":
            from langchain_openai import ChatOpenAI

            return ChatOpenAI(
                model=choice.model_name,
                api_key=api_key,
                base_url=OPENROUTER_BASE_URL,
                temperature=0,
            )
    except ImportError as error:
        raise RuntimeError(
            f"{choice.env_var} is set but the {choice.provider} package is not "
            f"installed. Run: {INSTALL_HINTS[choice.provider]}"
        ) from error

    raise RuntimeError(f"Unknown provider: {choice.provider}")
