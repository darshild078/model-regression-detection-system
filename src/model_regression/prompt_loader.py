"""Load and validate versioned prompt configurations."""

from pathlib import Path

import yaml

from model_regression.config import PROJECT_ROOT
from model_regression.models import PromptConfig


DEFAULT_PROMPT_PATH = PROJECT_ROOT / "prompts" / "classifier_v1.yaml"


def load_prompt_config(
    prompt_path: Path | None = None,
) -> PromptConfig:
    """Load and validate a prompt configuration from YAML."""

    path = prompt_path or DEFAULT_PROMPT_PATH

    if not path.exists():
        raise FileNotFoundError(f"Prompt configuration not found: {path}")

    with path.open("r", encoding="utf-8") as prompt_file:
        raw_prompt = yaml.safe_load(prompt_file)

    if not isinstance(raw_prompt, dict):
        raise ValueError(f"Prompt configuration must contain a YAML object: {path}")

    return PromptConfig.model_validate(raw_prompt)
