"""Model providers used by the email classifier."""

from typing import Protocol

from openai import APIError, AsyncOpenAI

from model_regression.models import (
    EmailCategory,
    EmailClassificationRequest,
    EmailClassificationResult,
    PromptConfig,
    ProviderResult,
)


class ClassificationError(RuntimeError):
    """Raised when a provider cannot produce a valid classification."""


class ClassificationProvider(Protocol):
    """Interface implemented by classification providers."""

    name: str

    async def classify(
        self,
        request: EmailClassificationRequest,
        prompt: PromptConfig,
    ) -> ProviderResult:
        """Classify one customer-support email."""


class MockClassificationProvider:
    """Free deterministic provider for local development and tests."""

    name = "mock"

    async def classify(
        self,
        request: EmailClassificationRequest,
        prompt: PromptConfig,
    ) -> ProviderResult:
        text = request.email_text.casefold()

        if any(
            keyword in text
            for keyword in (
                "charged",
                "charge",
                "payment",
                "invoice",
                "refund",
                "subscription",
                "billing",
                "price",
            )
        ):
            category = EmailCategory.BILLING
            summary = "The customer reports a billing-related issue."

        elif any(
            keyword in text
            for keyword in (
                "error",
                "bug",
                "crash",
                "broken",
                "not working",
                "blank page",
                "slow",
                "outage",
            )
        ):
            category = EmailCategory.TECHNICAL
            summary = "The customer reports a technical issue."

        elif any(
            keyword in text
            for keyword in (
                "login",
                "log in",
                "password",
                "account",
                "verification",
                "profile",
                "access",
            )
        ):
            category = EmailCategory.ACCOUNT
            summary = "The customer reports an account-related issue."

        else:
            category = EmailCategory.GENERAL
            summary = "The customer has a general support request."

        return ProviderResult(
            output=EmailClassificationResult(
                category=category,
                summary=summary,
            ),
            model=prompt.model,
        )


class OpenAIClassificationProvider:
    """OpenAI Responses API implementation of the classifier provider."""

    name = "openai"

    def __init__(
        self,
        api_key: str,
        timeout_seconds: float,
    ) -> None:
        if not api_key:
            raise ValueError("An OpenAI API key is required.")

        self._client = AsyncOpenAI(
            api_key=api_key,
            timeout=timeout_seconds,
            max_retries=0,
        )

    async def classify(
        self,
        request: EmailClassificationRequest,
        prompt: PromptConfig,
    ) -> ProviderResult:
        input_messages: list[dict[str, str]] = [
            {
                "role": "system",
                "content": prompt.system_prompt,
            }
        ]

        for example in prompt.few_shot_examples:
            input_messages.extend(
                [
                    {
                        "role": "user",
                        "content": example.email_text,
                    },
                    {
                        "role": "assistant",
                        "content": example.output.model_dump_json(),
                    },
                ]
            )

        input_messages.append(
            {
                "role": "user",
                "content": request.email_text,
            }
        )

        try:
            response = await self._client.responses.parse(
                model=prompt.model,
                input=input_messages,
                temperature=prompt.temperature,
                max_output_tokens=prompt.max_output_tokens,
                text_format=EmailClassificationResult,
            )
        except APIError as exc:
            raise ClassificationError(f"OpenAI request failed: {exc.__class__.__name__}") from exc

        if response.output_parsed is None:
            raise ClassificationError("OpenAI returned no parsed classification output.")

        output = EmailClassificationResult.model_validate(response.output_parsed)

        return ProviderResult(
            output=output,
            model=prompt.model,
            response_id=response.id,
        )
