"""Command-line interface for the regression detection system."""

import argparse
from collections.abc import Callable

from model_regression.config import RuntimeSettings, load_threshold_config


def check_config() -> None:
    """Validate configuration and display a safe summary."""
    runtime_settings = RuntimeSettings()
    thresholds = load_threshold_config()

    print("Configuration is valid.")
    print("Runtime settings:")
    print(f"  Database: {runtime_settings.database_path}")
    print(f"  Reports: {runtime_settings.reports_dir}")
    print(f"  Log level: {runtime_settings.log_level}")
    print(f"  OpenAI API key configured: {bool(runtime_settings.openai_api_key)}")
    print(f"  Slack webhook configured: {bool(runtime_settings.slack_webhook_url)}")
    print("Evaluation thresholds:")
    print(f"  Minimum overall pass rate: {thresholds.quality.minimum_overall_pass_rate:.0%}")
    print(f"  Minimum critical pass rate: {thresholds.quality.minimum_critical_pass_rate:.0%}")
    print(f"  Warning regression: {thresholds.quality.warning_drop_pp} percentage points")
    print(f"  Critical regression: {thresholds.quality.critical_drop_pp} percentage points")
    print(f"  Evaluation concurrency: {thresholds.execution.concurrency}")


def build_parser() -> argparse.ArgumentParser:
    """Create the command-line argument parser."""
    parser = argparse.ArgumentParser(
        prog="model-regression",
        description="Evaluate LLM changes against a golden dataset.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    check_config_parser = subparsers.add_parser(
        "check-config",
        help="Validate runtime and threshold configuration.",
    )
    check_config_parser.set_defaults(handler=check_config)
    return parser


def main() -> None:
    """Run the CLI."""
    parser = build_parser()
    arguments = parser.parse_args()
    handler: Callable[[], None] = arguments.handler
    handler()


if __name__ == "__main__":
    main()
