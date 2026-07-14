"""Customer-support email classification service."""

from model_regression.models import (
    ClassificationExecution,
    EmailClassificationRequest,
    PromptConfig,
)
from model_regression.providers import ClassificationProvider


class EmailClassifier:
    """Orchestrates input validation and provider execution."""

    def __init__(
        self,
        provider: ClassificationProvider,
    ) -> None:
        self._provider = provider

    async def classify(
        self,
        email_text: str,
        prompt: PromptConfig,
    ) -> ClassificationExecution:
        request = EmailClassificationRequest(
            email_text=email_text,
        )

        provider_result = await self._provider.classify(
            request=request,
            prompt=prompt,
        )

        return ClassificationExecution(
            input=request,
            output=provider_result.output,
            prompt_version=prompt.version,
            model=provider_result.model,
            provider=self._provider.name,
            response_id=provider_result.response_id,
        )
