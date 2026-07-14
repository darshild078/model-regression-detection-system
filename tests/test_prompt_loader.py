"""Tests for prompt configuration loading."""

from pathlib import Path

import pytest
from pydantic import ValidationError

from model_regression.models import EmailCategory
from model_regression.prompt_loader import load_prompt_config


def test_default_prompt_loads() -> None:
    prompt = load_prompt_config()

    assert prompt.version == "classifier-v1"
    assert prompt.model == "gpt-4o-mini-2024-07-18"
    assert prompt.temperature == 0.0
    assert len(prompt.few_shot_examples) == 4

    first_example = prompt.few_shot_examples[0]

    assert first_example.output.category == EmailCategory.BILLING


def test_missing_prompt_file_raises_error(tmp_path: Path) -> None:
    missing_path = tmp_path / "missing.yaml"

    with pytest.raises(FileNotFoundError):
        load_prompt_config(missing_path)


def test_invalid_prompt_category_is_rejected(tmp_path: Path) -> None:
    prompt_path = tmp_path / "invalid.yaml"

    prompt_path.write_text(
        """
version: classifier-v1
created_at: "2026-07-14"
description: Invalid test prompt.
model: gpt-4o-mini-2024-07-18
temperature: 0
max_output_tokens: 120
system_prompt: Classify the email.
few_shot_examples:
  - email_text: I was charged twice.
    output:
      category: payment
      summary: The customer was charged twice.
""",
        encoding="utf-8",
    )

    with pytest.raises(ValidationError):
        load_prompt_config(prompt_path)


def test_prompt_rejects_unknown_fields(tmp_path: Path) -> None:
    prompt_path = tmp_path / "invalid.yaml"

    prompt_path.write_text(
        """
version: classifier-v1
created_at: "2026-07-14"
description: Invalid test prompt.
model: gpt-4o-mini-2024-07-18
temperature: 0
max_output_tokens: 120
system_prompt: Classify the email.
unsupported_setting: true
few_shot_examples: []
""",
        encoding="utf-8",
    )

    with pytest.raises(ValidationError):
        load_prompt_config(prompt_path)
