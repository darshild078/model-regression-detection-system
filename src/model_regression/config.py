"""Application and evaluation configuration."""

from pathlib import Path

import yaml
from pydantic import BaseModel, Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class RuntimeSettings(BaseSettings):
    """Environment-based runtime settings."""

    openai_api_key: SecretStr | None = None
    slack_webhook_url: SecretStr | None = None
    database_path: Path = PROJECT_ROOT / "data" / "evaluations.db"
    reports_dir: Path = PROJECT_ROOT / "reports"
    log_level: str = "INFO"
    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )


class QualityThresholds(BaseModel):
    """Thresholds used to decide whether an evaluation passes."""

    minimum_overall_pass_rate: float = Field(ge=0.0, le=1.0)
    minimum_critical_pass_rate: float = Field(ge=0.0, le=1.0)
    warning_drop_pp: float = Field(ge=0.0)
    critical_drop_pp: float = Field(ge=0.0)
    minimum_summary_score: float = Field(ge=1.0, le=5.0)
    maximum_hallucination_count: int = Field(ge=0)
    maximum_schema_failure_count: int = Field(ge=0)

    @model_validator(mode="after")
    def validate_regression_thresholds(self) -> "QualityThresholds":
        """Ensure the critical threshold is larger than the warning threshold."""
        if self.critical_drop_pp <= self.warning_drop_pp:
            raise ValueError("critical_drop_pp must be greater than warning_drop_pp")
        return self


class ExecutionSettings(BaseModel):
    """Configuration controlling evaluation execution."""

    concurrency: int = Field(ge=1, le=50)
    max_retries: int = Field(ge=0, le=10)
    timeout_seconds: int = Field(gt=0)
    maximum_incomplete_rate: float = Field(ge=0.0, le=1.0)


class ThresholdConfig(BaseModel):
    """Complete threshold configuration."""

    quality: QualityThresholds
    execution: ExecutionSettings


def load_threshold_config(
    config_path: Path | None = None,
) -> ThresholdConfig:
    """Load and validate evaluation thresholds from YAML."""
    path = config_path or PROJECT_ROOT / "config" / "thresholds.yaml"
    if not path.exists():
        raise FileNotFoundError(f"Threshold configuration not found: {path}")
    with path.open("r", encoding="utf-8") as config_file:
        raw_config = yaml.safe_load(config_file) or {}
    return ThresholdConfig.model_validate(raw_config)
