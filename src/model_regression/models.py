# ruff: noqa: UP042
"""Typed contracts used by the classification pipeline."""

from datetime import date, datetime
from enum import Enum

from pydantic import BaseModel, ConfigDict, Field


class StrictModel(BaseModel):
    """Base model that rejects unknown fields and strips whitespace."""

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
    )


class EmailCategory(str, Enum):
    """Supported customer-support email categories."""

    BILLING = "billing"
    TECHNICAL = "technical"
    ACCOUNT = "account"
    GENERAL = "general"


class EmailClassificationRequest(StrictModel):
    """Input contract for the email classifier."""

    email_text: str = Field(
        min_length=1,
        max_length=20_000,
    )


class EmailClassificationResult(StrictModel):
    """Structured output returned by the classifier."""

    category: EmailCategory
    summary: str = Field(
        min_length=1,
        max_length=300,
    )


class FewShotExample(StrictModel):
    """One example embedded into a prompt configuration."""

    email_text: str = Field(
        min_length=1,
        max_length=20_000,
    )
    output: EmailClassificationResult


class PromptConfig(StrictModel):
    """Versioned configuration for a classifier prompt."""

    version: str = Field(
        min_length=1,
        pattern=r"^[a-z0-9][a-z0-9._-]*$",
    )
    created_at: date
    description: str = Field(min_length=1)

    model: str = Field(min_length=1)
    temperature: float = Field(ge=0.0, le=2.0)
    max_output_tokens: int = Field(ge=32, le=512)

    system_prompt: str = Field(min_length=1)
    few_shot_examples: list[FewShotExample] = Field(default_factory=list)


class PromptMetadata(StrictModel):
    """Immutable metadata derived from a prompt configuration."""

    version: str
    file_name: str
    file_path: str

    content_hash: str = Field(
        min_length=64,
        max_length=64,
        pattern=r"^[a-f0-9]{64}$",
    )
    behavior_hash: str = Field(
        min_length=64,
        max_length=64,
        pattern=r"^[a-f0-9]{64}$",
    )

    model: str
    created_at: date
    discovered_at: datetime


class LoadedPrompt(StrictModel):
    """Validated prompt together with reproducibility metadata."""

    config: PromptConfig
    metadata: PromptMetadata


class ProviderResult(StrictModel):
    """Normalized result returned by any model provider."""

    output: EmailClassificationResult
    model: str
    response_id: str | None = None


class ClassificationExecution(StrictModel):
    """Complete result produced by the classifier service."""

    request: EmailClassificationRequest
    output: EmailClassificationResult

    prompt_version: str
    prompt_content_hash: str
    prompt_behavior_hash: str

    model: str
    provider: str
    response_id: str | None = None
