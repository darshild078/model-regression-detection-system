"""Tests for prompt configuration loading."""

from pathlib import Path

import pytest
from pydantic import ValidationError

from model_regression.models import EmailCategory
from model_regression.prompt_loader import (
    build_canonical_prompt_data,
    calculate_prompt_behavior_hash,
    calculate_prompt_hash,
    load_prompt,
    load_prompt_config,
)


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


def test_loaded_prompt_contains_reproducibility_metadata() -> None:
    loaded_prompt = load_prompt()

    assert loaded_prompt.metadata.version == "classifier-v1"
    assert loaded_prompt.metadata.file_name == "classifier_v1.yaml"
    assert loaded_prompt.metadata.model == "gpt-4o-mini-2024-07-18"

    assert len(loaded_prompt.metadata.content_hash) == 64
    assert len(loaded_prompt.metadata.behavior_hash) == 64
    assert all(c in "0123456789abcdef" for c in loaded_prompt.metadata.content_hash)
    assert all(c in "0123456789abcdef" for c in loaded_prompt.metadata.behavior_hash)


def test_prompt_hash_is_stable() -> None:
    prompt = load_prompt_config()

    first_hash = calculate_prompt_hash(prompt)
    second_hash = calculate_prompt_hash(prompt)
    assert first_hash == second_hash

    first_behavior_hash = calculate_prompt_behavior_hash(prompt)
    second_behavior_hash = calculate_prompt_behavior_hash(prompt)
    assert first_behavior_hash == second_behavior_hash


def test_prompt_hash_changes_when_system_prompt_changes() -> None:
    prompt = load_prompt_config()

    changed_prompt = prompt.model_copy(
        update={
            "system_prompt": (
                prompt.system_prompt + "\nAlways prioritize security-related concerns."
            )
        }
    )

    assert calculate_prompt_hash(prompt) != calculate_prompt_hash(changed_prompt)
    assert calculate_prompt_behavior_hash(prompt) != calculate_prompt_behavior_hash(changed_prompt)


def test_behavior_hash_ignores_description_changes() -> None:
    prompt = load_prompt_config()

    changed_prompt = prompt.model_copy(update={"description": "Updated documentation text."})

    assert calculate_prompt_hash(prompt) != calculate_prompt_hash(changed_prompt)
    assert calculate_prompt_behavior_hash(prompt) == calculate_prompt_behavior_hash(changed_prompt)


def test_behavior_hash_changes_when_temperature_changes() -> None:
    prompt = load_prompt_config()

    changed_prompt = prompt.model_copy(update={"temperature": 0.5})

    assert calculate_prompt_behavior_hash(prompt) != calculate_prompt_behavior_hash(changed_prompt)


def test_canonical_data_is_json_compatible() -> None:
    prompt = load_prompt_config()

    data = build_canonical_prompt_data(prompt)

    assert data["created_at"] == "2026-07-14"
    assert data["version"] == "classifier-v1"


def test_yaml_formatting_and_key_ordering_invariance(tmp_path: Path) -> None:
    # Two YAML contents with different key orders and formatting (spacing/quoting)
    yaml_content_1 = """
version: classifier-v1
created_at: 2026-07-14
description: "Initial customer-support email classification prompt."
model: gpt-4o-mini-2024-07-18
temperature: 0.0
max_output_tokens: 120
system_prompt: |
  You classify customer-support emails into exactly one category.
few_shot_examples: []
"""
    yaml_content_2 = """
model: gpt-4o-mini-2024-07-18
version: "classifier-v1"
created_at: '2026-07-14'
description: Initial customer-support email classification prompt.
temperature: 0.00
max_output_tokens: 120
system_prompt: |
  You classify customer-support emails into exactly one category.
few_shot_examples:
  []
"""
    path1 = tmp_path / "prompt1.yaml"
    path2 = tmp_path / "prompt2.yaml"
    path1.write_text(yaml_content_1, encoding="utf-8")
    path2.write_text(yaml_content_2, encoding="utf-8")

    prompt1 = load_prompt_config(path1)
    prompt2 = load_prompt_config(path2)

    assert prompt1 == prompt2
    assert calculate_prompt_hash(prompt1) == calculate_prompt_hash(prompt2)
    assert calculate_prompt_behavior_hash(prompt1) == calculate_prompt_behavior_hash(prompt2)
