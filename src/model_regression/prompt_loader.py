"""Load, validate and fingerprint versioned prompt configurations."""

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

from model_regression.config import PROJECT_ROOT
from model_regression.models import (
    LoadedPrompt,
    PromptConfig,
    PromptMetadata,
)

DEFAULT_PROMPT_PATH = PROJECT_ROOT / "prompts" / "classifier_v1.yaml"


def load_prompt_config(
    prompt_path: Path | None = None,
) -> PromptConfig:
    """Load and validate a prompt configuration from YAML."""

    path = (prompt_path or DEFAULT_PROMPT_PATH).resolve()

    if not path.exists():
        raise FileNotFoundError(f"Prompt configuration not found: {path}")

    if not path.is_file():
        raise ValueError(f"Prompt path must point to a file: {path}")

    with path.open("r", encoding="utf-8") as prompt_file:
        raw_prompt = yaml.safe_load(prompt_file)

    if not isinstance(raw_prompt, dict):
        raise ValueError(f"Prompt configuration must contain a YAML object: {path}")

    return PromptConfig.model_validate(raw_prompt)


def build_canonical_prompt_data(
    prompt: PromptConfig,
) -> dict[str, Any]:
    """Build a deterministic representation of a prompt configuration."""

    return prompt.model_dump(
        mode="json",
        exclude_none=False,
    )


def calculate_prompt_hash(
    prompt: PromptConfig,
) -> str:
    """Calculate a stable SHA-256 hash from validated prompt content."""

    canonical_data = build_canonical_prompt_data(prompt)

    canonical_json = json.dumps(
        canonical_data,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )

    return hashlib.sha256(canonical_json.encode("utf-8")).hexdigest()


def load_prompt(
    prompt_path: Path | None = None,
) -> LoadedPrompt:
    """Load a prompt together with reproducibility metadata."""

    path = (prompt_path or DEFAULT_PROMPT_PATH).resolve()
    prompt_config = load_prompt_config(path)

    metadata = PromptMetadata(
        version=prompt_config.version,
        file_name=path.name,
        file_path=str(path),
        content_hash=calculate_prompt_hash(prompt_config),
        behavior_hash=calculate_prompt_behavior_hash(prompt_config),
        model=prompt_config.model,
        created_at=prompt_config.created_at,
        discovered_at=datetime.now(UTC),
    )

    return LoadedPrompt(
        config=prompt_config,
        metadata=metadata,
    )


def build_behavioral_prompt_data(
    prompt: PromptConfig,
) -> dict[str, Any]:
    """Build prompt data containing only behavior-affecting settings."""

    return {
        "model": prompt.model,
        "temperature": prompt.temperature,
        "max_output_tokens": prompt.max_output_tokens,
        "system_prompt": prompt.system_prompt,
        "few_shot_examples": [
            example.model_dump(
                mode="json",
                exclude_none=False,
            )
            for example in prompt.few_shot_examples
        ],
    }


def calculate_data_hash(
    data: dict[str, Any],
) -> str:
    """Calculate a stable SHA-256 hash from JSON-compatible data."""

    canonical_json = json.dumps(
        data,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )

    return hashlib.sha256(canonical_json.encode("utf-8")).hexdigest()


def calculate_prompt_behavior_hash(
    prompt: PromptConfig,
) -> str:
    """Calculate a hash of only behavior-affecting prompt settings."""

    return calculate_data_hash(build_behavioral_prompt_data(prompt))
