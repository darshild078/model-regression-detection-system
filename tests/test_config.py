"""Tests for project configuration."""

from pathlib import Path

import pytest
from pydantic import ValidationError

from model_regression.config import load_threshold_config


def test_default_threshold_config_loads() -> None:
    """The repository's default configuration should be valid."""

    config = load_threshold_config()

    assert config.quality.minimum_overall_pass_rate == 0.90
    assert config.quality.minimum_critical_pass_rate == 1.00
    assert config.execution.concurrency == 5
    assert config.execution.max_retries == 2


def test_missing_config_file_raises_error(tmp_path: Path) -> None:
    """A clear error should be raised when the file does not exist."""

    missing_path = tmp_path / "missing.yaml"

    with pytest.raises(FileNotFoundError):
        load_threshold_config(missing_path)


def test_critical_threshold_must_exceed_warning_threshold(
    tmp_path: Path,
) -> None:
    """Critical regression threshold must be stricter than warning."""

    invalid_config = tmp_path / "invalid.yaml"
    invalid_config.write_text(
        """
quality:
  minimum_overall_pass_rate: 0.90
  minimum_critical_pass_rate: 1.00
  warning_drop_pp: 8.0
  critical_drop_pp: 3.0
  minimum_summary_score: 3.5
  maximum_hallucination_count: 0
  maximum_schema_failure_count: 0

execution:
  concurrency: 5
  max_retries: 2
  timeout_seconds: 45
  maximum_incomplete_rate: 0.05
""",
        encoding="utf-8",
    )

    with pytest.raises(ValidationError):
        load_threshold_config(invalid_config)
