from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from model_provider import ProviderConfig


import os
from dotenv import load_dotenv

@dataclass
class LabConfig:
    """Student TODO: define the shared configuration for the lab.

    Hints:
    - Keep paths for the repo root, dataset directory, and state directory.
    - Add compact-memory settings such as threshold and number of messages to keep.
    - Add provider settings for `openai`, `custom`, `gemini`, `anthropic`, `ollama`, and `openrouter`.
    """

    base_dir: Path
    data_dir: Path
    state_dir: Path
    compact_threshold_tokens: int
    compact_keep_messages: int
    model: ProviderConfig
    judge_model: ProviderConfig


def load_config(base_dir: Path | None = None) -> LabConfig:
    """Student TODO: load environment variables and return a LabConfig.

    Pseudocode:
    1. Resolve the repo root or default to the current file parent.
    2. Optionally load values from `.env`.
    3. Create `state/` if it does not exist.
    4. Return a populated LabConfig instance.
    """

    root = (base_dir or Path(__file__).resolve().parent.parent).resolve()

    # Load environmental variables from .env
    env_path = root / ".env"
    if env_path.exists():
        load_dotenv(dotenv_path=env_path)
    else:
        load_dotenv()

    # Create state directory
    state_dir = root / "state"
    state_dir.mkdir(parents=True, exist_ok=True)

    # Resolve active model provider
    provider = os.environ.get("LLM_PROVIDER", "openai").lower()
    model_name = os.environ.get("LLM_MODEL", "gpt-4o-mini")
    temperature = float(os.environ.get("LLM_TEMPERATURE", "0.0"))

    api_key = os.environ.get("LLM_API_KEY")
    if not api_key:
        if provider == "openai":
            api_key = os.environ.get("OPENAI_API_KEY")
        elif provider == "gemini":
            api_key = os.environ.get("GEMINI_API_KEY")
        elif provider == "anthropic":
            api_key = os.environ.get("ANTHROPIC_API_KEY")
        elif provider == "openrouter":
            api_key = os.environ.get("OPENROUTER_API_KEY")
        elif provider == "custom":
            api_key = os.environ.get("CUSTOM_API_KEY")

    base_url = os.environ.get("LLM_BASE_URL")
    if not base_url and provider == "custom":
        base_url = os.environ.get("CUSTOM_BASE_URL")
    elif not base_url and provider == "openrouter":
        base_url = "https://openrouter.ai/api/v1"

    model_config = ProviderConfig(
        provider=provider,
        model_name=model_name,
        temperature=temperature,
        api_key=api_key,
        base_url=base_url
    )

    # Resolve judge model provider
    judge_provider = os.environ.get("JUDGE_PROVIDER", provider).lower()
    judge_model_name = os.environ.get("JUDGE_MODEL", "gpt-4o-mini" if judge_provider == "openai" else model_name)
    judge_temp = float(os.environ.get("JUDGE_TEMPERATURE", "0.0"))
    judge_key = os.environ.get("JUDGE_API_KEY")
    if not judge_key:
        if judge_provider == "openai":
            judge_key = os.environ.get("OPENAI_API_KEY")
        elif judge_provider == "gemini":
            judge_key = os.environ.get("GEMINI_API_KEY")

    judge_config = ProviderConfig(
        provider=judge_provider,
        model_name=judge_model_name,
        temperature=judge_temp,
        api_key=judge_key or api_key,
        base_url=os.environ.get("JUDGE_BASE_URL")
    )

    compact_threshold = int(os.environ.get("COMPACT_THRESHOLD_TOKENS", "1000"))
    compact_keep = int(os.environ.get("COMPACT_KEEP_MESSAGES", "4"))

    return LabConfig(
        base_dir=root,
        data_dir=root / "data",
        state_dir=state_dir,
        compact_threshold_tokens=compact_threshold,
        compact_keep_messages=compact_keep,
        model=model_config,
        judge_model=judge_config
    )
