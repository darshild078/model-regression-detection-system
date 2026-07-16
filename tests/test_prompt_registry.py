"""Tests for prompt discovery and version integrity."""

from pathlib import Path

import pytest

from model_regression.prompt_registry import (
    DuplicatePromptBehaviorError,
    DuplicatePromptVersionError,
    discover_prompt_files,
    get_prompt_by_version,
    load_prompt_registry,
)

BASE_PROMPT = """
version: {version}
created_at: "2026-07-16"
description: {description}

model: gpt-4o-mini-2024-07-18
temperature: {temperature}
max_output_tokens: 120

system_prompt: |
  Classify the customer email into one supported category.

few_shot_examples: []
"""


def write_prompt(
    directory: Path,
    *,
    file_name: str,
    version: str,
    description: str = "Test prompt.",
    temperature: float = 0.0,
) -> Path:
    """Write one valid prompt file for registry testing."""

    prompt_path = directory / file_name
    prompt_path.write_text(
        BASE_PROMPT.format(
            version=version,
            description=description,
            temperature=temperature,
        ),
        encoding="utf-8",
    )

    return prompt_path


def test_prompt_files_are_discovered_in_stable_order(
    tmp_path: Path,
) -> None:
    write_prompt(
        tmp_path,
        file_name="classifier_V2.yml",
        version="classifier-v2",
        temperature=0.2,
    )
    write_prompt(
        tmp_path,
        file_name="classifier_v1.yaml",
        version="classifier-v1",
        temperature=0.0,
    )

    files = discover_prompt_files(tmp_path)

    assert [file.name for file in files] == [
        "classifier_v1.yaml",
        "classifier_V2.yml",
    ]


def test_registry_loads_unique_prompts(
    tmp_path: Path,
) -> None:
    write_prompt(
        tmp_path,
        file_name="classifier_v1.yaml",
        version="classifier-v1",
        temperature=0.0,
    )
    write_prompt(
        tmp_path,
        file_name="classifier_v2.yaml",
        version="classifier-v2",
        temperature=0.2,
    )

    prompts = load_prompt_registry(tmp_path)

    assert len(prompts) == 2
    assert prompts[0].metadata.version == "classifier-v1"
    assert prompts[1].metadata.version == "classifier-v2"


def test_duplicate_prompt_versions_are_rejected(
    tmp_path: Path,
) -> None:
    write_prompt(
        tmp_path,
        file_name="first.yaml",
        version="classifier-v1",
        temperature=0.0,
    )
    write_prompt(
        tmp_path,
        file_name="second.yaml",
        version="classifier-v1",
        temperature=0.5,
    )

    with pytest.raises(
        DuplicatePromptVersionError,
        match="classifier-v1",
    ):
        load_prompt_registry(tmp_path)


def test_duplicate_behavior_is_rejected(
    tmp_path: Path,
) -> None:
    write_prompt(
        tmp_path,
        file_name="classifier_v1.yaml",
        version="classifier-v1",
        description="First description.",
    )
    write_prompt(
        tmp_path,
        file_name="classifier_v2.yaml",
        version="classifier-v2",
        description="Different description.",
    )

    with pytest.raises(DuplicatePromptBehaviorError):
        load_prompt_registry(tmp_path)


def test_behavior_change_allows_new_version(
    tmp_path: Path,
) -> None:
    write_prompt(
        tmp_path,
        file_name="classifier_v1.yaml",
        version="classifier-v1",
        temperature=0.0,
    )
    write_prompt(
        tmp_path,
        file_name="classifier_v2.yaml",
        version="classifier-v2",
        temperature=0.4,
    )

    prompts = load_prompt_registry(tmp_path)

    assert len(prompts) == 2


def test_prompt_can_be_retrieved_by_version(
    tmp_path: Path,
) -> None:
    write_prompt(
        tmp_path,
        file_name="classifier_v1.yaml",
        version="classifier-v1",
        temperature=0.0,
    )

    prompt = get_prompt_by_version(
        "classifier-v1",
        tmp_path,
    )

    assert prompt.config.version == "classifier-v1"


def test_unknown_prompt_version_raises_error(
    tmp_path: Path,
) -> None:
    write_prompt(
        tmp_path,
        file_name="classifier_v1.yaml",
        version="classifier-v1",
    )

    with pytest.raises(
        LookupError,
        match="classifier-v99",
    ):
        get_prompt_by_version(
            "classifier-v99",
            tmp_path,
        )


def test_missing_prompts_dir_raises_file_not_found_error(
    tmp_path: Path,
) -> None:
    missing_dir = tmp_path / "does_not_exist"
    with pytest.raises(FileNotFoundError):
        discover_prompt_files(missing_dir)


def test_file_supplied_instead_of_directory_raises_value_error(
    tmp_path: Path,
) -> None:
    file_path = tmp_path / "prompt.yaml"
    file_path.write_text("dummy", encoding="utf-8")
    with pytest.raises(ValueError, match="must be a directory"):
        discover_prompt_files(file_path)


def test_reject_duplicate_content_false_allows_identical_behavior(
    tmp_path: Path,
) -> None:
    write_prompt(
        tmp_path,
        file_name="classifier_v1.yaml",
        version="classifier-v1",
        temperature=0.0,
    )
    write_prompt(
        tmp_path,
        file_name="classifier_v2.yaml",
        version="classifier-v2",
        temperature=0.0,
    )

    # With reject_duplicate_content=False, should load fine even though behavior is identical
    prompts = load_prompt_registry(tmp_path, reject_duplicate_content=False)
    assert len(prompts) == 2


def test_metadata_only_changes_treated_as_duplicate_behavior(
    tmp_path: Path,
) -> None:
    write_prompt(
        tmp_path,
        file_name="classifier_v1.yaml",
        version="classifier-v1",
        description="First desc",
        temperature=0.0,
    )
    write_prompt(
        tmp_path,
        file_name="classifier_v2.yaml",
        version="classifier-v2",
        description="Second different desc",
        temperature=0.0,
    )

    # Even though description differs (content_hash is different), behavioral fields are same
    with pytest.raises(DuplicatePromptBehaviorError):
        load_prompt_registry(tmp_path)
