"""Tests for classifier execution and providers."""

import asyncio

import pytest

from model_regression.classifier import EmailClassifier
from model_regression.models import (
    EmailCategory,
    EmailClassificationRequest,
    EmailClassificationResult,
    PromptConfig,
    ProviderResult,
)
from model_regression.prompt_loader import load_prompt
from model_regression.providers import MockClassificationProvider


class StubProvider:
    """Controlled provider used to test classifier orchestration."""

    name = "stub"

    async def classify(
        self,
        request: EmailClassificationRequest,
        prompt: PromptConfig,
    ) -> ProviderResult:
        assert request.email_text
        assert prompt.version == "classifier-v1"

        return ProviderResult(
            output=EmailClassificationResult(
                category=EmailCategory.ACCOUNT,
                summary="The customer cannot access their account.",
            ),
            model=prompt.model,
            response_id="response-test-001",
        )


def test_classifier_returns_execution_metadata() -> None:
    prompt = load_prompt()
    classifier = EmailClassifier(provider=StubProvider())

    result = asyncio.run(
        classifier.classify(
            email_text="I cannot log in to my account.",
            prompt=prompt,
        )
    )

    assert result.request.email_text == "I cannot log in to my account."
    assert result.output.category == EmailCategory.ACCOUNT
    assert result.provider == "stub"
    assert result.prompt_version == "classifier-v1"
    assert len(result.prompt_content_hash) == 64
    assert len(result.prompt_behavior_hash) == 64
    assert result.model == "gpt-4o-mini-2024-07-18"
    assert result.response_id == "response-test-001"


@pytest.mark.parametrize(
    ("email_text", "expected_category"),
    [
        (
            "I was charged twice for my plan.",
            EmailCategory.BILLING,
        ),
        (
            "The application crashes when I upload a file.",
            EmailCategory.TECHNICAL,
        ),
        (
            "I forgot my password and cannot log in.",
            EmailCategory.ACCOUNT,
        ),
        (
            "Do you provide customer support on Sunday?",
            EmailCategory.GENERAL,
        ),
    ],
)
def test_mock_provider_classification(
    email_text: str,
    expected_category: EmailCategory,
) -> None:
    loaded_prompt = load_prompt()
    provider = MockClassificationProvider()

    result = asyncio.run(
        provider.classify(
            request=EmailClassificationRequest(
                email_text=email_text,
            ),
            prompt=loaded_prompt.config,
        )
    )

    assert result.output.category == expected_category
