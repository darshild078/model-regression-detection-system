"""Tests for classifier data contracts."""

import pytest
from pydantic import ValidationError

from model_regression.models import (
    EmailCategory,
    EmailClassificationRequest,
    EmailClassificationResult,
)


def test_valid_classification_result() -> None:
    result = EmailClassificationResult(
        category="billing",
        summary="The customer reports a duplicate charge.",
    )

    assert result.category == EmailCategory.BILLING
    assert result.summary == "The customer reports a duplicate charge."


def test_unknown_category_is_rejected() -> None:
    with pytest.raises(ValidationError):
        EmailClassificationResult(
            category="payment",
            summary="The customer has a payment issue.",
        )


def test_extra_output_fields_are_rejected() -> None:
    with pytest.raises(ValidationError):
        EmailClassificationResult.model_validate(
            {
                "category": "billing",
                "summary": "The customer has a billing issue.",
                "confidence": 0.95,
            }
        )


def test_blank_email_is_rejected() -> None:
    with pytest.raises(ValidationError):
        EmailClassificationRequest(email_text="   ")


def test_blank_summary_is_rejected() -> None:
    with pytest.raises(ValidationError):
        EmailClassificationResult(
            category="general",
            summary="   ",
        )
