"""Command-line interface for the regression detection system."""

import argparse
import asyncio
from pathlib import Path

from pydantic import ValidationError

from model_regression.classifier import EmailClassifier
from model_regression.config import (
    PROJECT_ROOT,
    RuntimeSettings,
    load_threshold_config,
)
from model_regression.prompt_loader import load_prompt_config
from model_regression.providers import (
    ClassificationError,
    ClassificationProvider,
    MockClassificationProvider,
    OpenAIClassificationProvider,
)


def check_config(_: argparse.Namespace) -> None:
    """Validate configuration and display a safe summary."""

    runtime_settings = RuntimeSettings()
    thresholds = load_threshold_config()
    prompt = load_prompt_config()

    print("Configuration is valid.")
    print()
    print("Runtime settings:")
    print(f"  Database: {runtime_settings.database_path}")
    print(f"  Reports: {runtime_settings.reports_dir}")
    print(f"  Log level: {runtime_settings.log_level}")
    print(f"  OpenAI API key configured: {bool(runtime_settings.openai_api_key)}")
    print(f"  Slack webhook configured: {bool(runtime_settings.slack_webhook_url)}")

    print()
    print("Classifier prompt:")
    print(f"  Version: {prompt.version}")
    print(f"  Model: {prompt.model}")
    print(f"  Few-shot examples: {len(prompt.few_shot_examples)}")

    print()
    print("Evaluation thresholds:")
    print(f"  Minimum overall pass rate: {thresholds.quality.minimum_overall_pass_rate:.0%}")
    print(f"  Minimum critical pass rate: {thresholds.quality.minimum_critical_pass_rate:.0%}")
    print(f"  Warning regression: {thresholds.quality.warning_drop_pp} percentage points")
    print(f"  Critical regression: {thresholds.quality.critical_drop_pp} percentage points")
    print(f"  Evaluation concurrency: {thresholds.execution.concurrency}")


def build_provider(
    provider_name: str,
    runtime_settings: RuntimeSettings,
) -> ClassificationProvider:
    """Create the selected classification provider."""

    if provider_name == "mock":
        return MockClassificationProvider()

    if not runtime_settings.openai_api_key:
        raise ClassificationError("OPENAI_API_KEY is required when provider=openai.")

    thresholds = load_threshold_config()

    return OpenAIClassificationProvider(
        api_key=runtime_settings.openai_api_key,
        timeout_seconds=thresholds.execution.timeout_seconds,
    )


def classify_email(arguments: argparse.Namespace) -> None:
    """Classify an email using the selected provider."""

    runtime_settings = RuntimeSettings()
    prompt = load_prompt_config(Path(arguments.prompt))
    provider = build_provider(
        provider_name=arguments.provider,
        runtime_settings=runtime_settings,
    )

    classifier = EmailClassifier(provider=provider)

    result = asyncio.run(
        classifier.classify(
            email_text=arguments.email,
            prompt=prompt,
        )
    )

    print(result.model_dump_json(indent=2))


def build_parser() -> argparse.ArgumentParser:
    """Create the command-line argument parser."""

    parser = argparse.ArgumentParser(
        prog="model-regression",
        description="Evaluate LLM changes against a golden dataset.",
    )

    subparsers = parser.add_subparsers(
        dest="command",
        required=True,
    )

    check_config_parser = subparsers.add_parser(
        "check-config",
        help="Validate runtime, prompt and threshold configuration.",
    )
    check_config_parser.set_defaults(handler=check_config)

    classify_parser = subparsers.add_parser(
        "classify",
        help="Classify one customer-support email.",
    )
    classify_parser.add_argument(
        "--email",
        required=True,
        help="Customer-support email text.",
    )
    classify_parser.add_argument(
        "--provider",
        choices=("mock", "openai"),
        default="mock",
        help="Classification provider. Defaults to free mock mode.",
    )
    classify_parser.add_argument(
        "--prompt",
        default=str(PROJECT_ROOT / "prompts" / "classifier_v1.yaml"),
        help="Path to the prompt YAML file.",
    )
    classify_parser.set_defaults(handler=classify_email)

    return parser


def main() -> None:
    """Run the CLI."""

    parser = build_parser()
    arguments = parser.parse_args()

    try:
        arguments.handler(arguments)
    except (
        ClassificationError,
        FileNotFoundError,
        ValidationError,
        ValueError,
    ) as exc:
        parser.exit(
            status=1,
            message=f"Error: {exc}\n",
        )


if __name__ == "__main__":
    main()
