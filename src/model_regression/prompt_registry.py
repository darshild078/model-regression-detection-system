"""Discover and validate prompt versions stored in the repository."""

from collections import defaultdict
from pathlib import Path

from model_regression.config import PROJECT_ROOT
from model_regression.models import LoadedPrompt
from model_regression.prompt_loader import load_prompt

DEFAULT_PROMPTS_DIR = PROJECT_ROOT / "prompts"


class PromptRegistryError(ValueError):
    """Raised when the prompt registry contains invalid entries."""


class DuplicatePromptVersionError(PromptRegistryError):
    """Raised when multiple prompt files declare the same version."""


class DuplicatePromptBehaviorError(PromptRegistryError):
    """Raised when multiple prompt versions have identical behavior."""


def discover_prompt_files(
    prompts_dir: Path | None = None,
) -> list[Path]:
    """Return all YAML prompt files in stable order."""

    directory = (prompts_dir or DEFAULT_PROMPTS_DIR).resolve()

    if not directory.exists():
        raise FileNotFoundError(f"Prompts directory not found: {directory}")

    if not directory.is_dir():
        raise ValueError(f"Prompts path must be a directory: {directory}")

    seen = set()
    unique_files = []
    for path in list(directory.glob("*.yaml")) + list(directory.glob("*.yml")):
        resolved = path.resolve()
        if resolved not in seen:
            seen.add(resolved)
            unique_files.append(resolved)

    prompt_files = sorted(
        unique_files,
        key=lambda path: path.name.casefold(),
    )

    return prompt_files


def validate_unique_versions(
    prompts: list[LoadedPrompt],
) -> None:
    """Ensure every discovered prompt has a unique version."""

    by_version: dict[str, list[LoadedPrompt]] = defaultdict(list)

    for prompt in prompts:
        by_version[prompt.metadata.version].append(prompt)

    duplicates = {version: entries for version, entries in by_version.items() if len(entries) > 1}

    if not duplicates:
        return

    details = []

    for version, entries in sorted(duplicates.items()):
        file_names = ", ".join(entry.metadata.file_name for entry in entries)
        details.append(f"{version}: {file_names}")

    raise DuplicatePromptVersionError("Duplicate prompt versions found: " + "; ".join(details))


def validate_unique_behavior(
    prompts: list[LoadedPrompt],
) -> None:
    """Ensure different versions do not contain identical prompt behavior."""

    by_hash: dict[str, list[LoadedPrompt]] = defaultdict(list)

    for prompt in prompts:
        by_hash[prompt.metadata.behavior_hash].append(prompt)

    duplicates = {
        content_hash: entries for content_hash, entries in by_hash.items() if len(entries) > 1
    }

    if not duplicates:
        return

    details = []

    for content_hash, entries in sorted(duplicates.items()):
        versions = ", ".join(entry.metadata.version for entry in entries)
        details.append(f"{content_hash[:12]}: {versions}")

    raise DuplicatePromptBehaviorError(
        "Different prompt versions contain identical behavior: " + "; ".join(details)
    )


def load_prompt_registry(
    prompts_dir: Path | None = None,
    *,
    reject_duplicate_content: bool = True,
) -> list[LoadedPrompt]:
    """Load and validate every prompt in the repository."""

    prompt_files = discover_prompt_files(prompts_dir)

    prompts = [load_prompt(prompt_file) for prompt_file in prompt_files]

    validate_unique_versions(prompts)

    if reject_duplicate_content:
        validate_unique_behavior(prompts)

    return prompts


def get_prompt_by_version(
    version: str,
    prompts_dir: Path | None = None,
) -> LoadedPrompt:
    """Return one prompt using its declared version."""

    prompts = load_prompt_registry(prompts_dir)

    for prompt in prompts:
        if prompt.metadata.version == version:
            return prompt

    raise LookupError(f"Prompt version not found: {version}")
