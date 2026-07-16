"""Tests for the model regression CLI."""

import json
from unittest.mock import patch

import pytest

from model_regression.cli import main
from model_regression.prompt_registry import DEFAULT_PROMPTS_DIR


def test_cli_check_config(capsys) -> None:
    """Test the check-config CLI command."""
    with patch("sys.argv", ["model-regression", "check-config"]):
        main()
    captured = capsys.readouterr()
    assert "Configuration is valid." in captured.out
    assert "Runtime settings:" in captured.out
    assert "Classifier prompt:" in captured.out
    assert "Evaluation thresholds:" in captured.out


def test_cli_prompts_list(capsys) -> None:
    """Test the prompts list CLI command."""
    with patch("sys.argv", ["model-regression", "prompts", "list"]):
        main()
    captured = capsys.readouterr()
    assert "Available prompts:" in captured.out
    assert "- classifier-v1" in captured.out
    assert "File: classifier_v1.yaml" in captured.out
    assert "Model: gpt-4o-mini-2024-07-18" in captured.out


def test_cli_prompts_list_empty(capsys, tmp_path) -> None:
    """Test the prompts list CLI command when no prompts exist."""
    # We patch DEFAULT_PROMPTS_DIR to point to an empty directory
    with patch("model_regression.prompt_registry.DEFAULT_PROMPTS_DIR", tmp_path):
        with patch("sys.argv", ["model-regression", "prompts", "list"]):
            main()
    captured = capsys.readouterr()
    assert "No prompt configurations found." in captured.out.strip()


def test_cli_prompts_inspect_version(capsys) -> None:
    """Test prompt inspection by version."""
    with patch(
        "sys.argv", ["model-regression", "prompts", "inspect", "--version", "classifier-v1"]
    ):
        main()
    captured = capsys.readouterr()
    data = json.loads(captured.out)
    assert data["version"] == "classifier-v1"
    assert data["file_name"] == "classifier_v1.yaml"
    assert "content_hash" in data
    assert "behavior_hash" in data
    assert data["temperature"] == 0.0
    assert data["few_shot_example_count"] == 4


def test_cli_prompts_inspect_path(capsys) -> None:
    """Test prompt inspection by path."""
    prompt_path = DEFAULT_PROMPTS_DIR / "classifier_v1.yaml"
    with patch("sys.argv", ["model-regression", "prompts", "inspect", "--path", str(prompt_path)]):
        main()
    captured = capsys.readouterr()
    data = json.loads(captured.out)
    assert data["version"] == "classifier-v1"
    assert data["file_name"] == "classifier_v1.yaml"


def test_cli_prompts_inspect_mutually_exclusive(capsys) -> None:
    """Test inspect prompt raises SystemExit when missing version and path or using both."""
    with patch("sys.argv", ["model-regression", "prompts", "inspect"]):
        with pytest.raises(SystemExit):
            main()

    prompt_path = DEFAULT_PROMPTS_DIR / "classifier_v1.yaml"
    with patch(
        "sys.argv",
        [
            "model-regression",
            "prompts",
            "inspect",
            "--version",
            "classifier-v1",
            "--path",
            str(prompt_path),
        ],
    ):
        with pytest.raises(SystemExit):
            main()


def test_cli_classify(capsys) -> None:
    """Test the classify CLI command."""
    with patch(
        "sys.argv",
        ["model-regression", "classify", "--provider", "mock", "--email", "I was charged twice."],
    ):
        main()
    captured = capsys.readouterr()
    data = json.loads(captured.out)
    assert data["request"]["email_text"] == "I was charged twice."
    assert data["output"]["category"] == "billing"
    assert data["prompt_version"] == "classifier-v1"
    assert len(data["prompt_content_hash"]) == 64
    assert len(data["prompt_behavior_hash"]) == 64
    assert data["provider"] == "mock"


def test_cli_classify_missing_env_error(capsys) -> None:
    """Test that missing api key raises error when openai provider is requested."""
    with patch(
        "sys.argv", ["model-regression", "classify", "--provider", "openai", "--email", "Hello"]
    ):
        with patch("model_regression.cli.RuntimeSettings") as mock_settings:
            mock_settings.return_value.openai_api_key = None
            with pytest.raises(SystemExit) as excinfo:
                main()
            assert excinfo.value.code == 1

    captured = capsys.readouterr()
    assert "Error:" in captured.err


def test_cli_prompts_inspect_unknown_version_raises_lookuperror(capsys) -> None:
    """Test that looking up a missing version exits with code 1 and prints Error."""
    with patch(
        "sys.argv",
        ["model-regression", "prompts", "inspect", "--version", "classifier-nonexistent"],
    ):
        with pytest.raises(SystemExit) as excinfo:
            main()
        assert excinfo.value.code == 1

    captured = capsys.readouterr()
    assert "Error: Prompt version not found: classifier-nonexistent" in captured.err
