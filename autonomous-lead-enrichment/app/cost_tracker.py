from dataclasses import dataclass
from math import isfinite
from typing import Mapping, Optional

from app.llm import LLMResponse


@dataclass(frozen=True)
class ModelPricing:
    """Configured USD prices per one million input and output tokens."""

    input_cost_per_million_tokens: float
    output_cost_per_million_tokens: float

    def __post_init__(self) -> None:
        for field_name, amount in (
            ("input_cost_per_million_tokens", self.input_cost_per_million_tokens),
            ("output_cost_per_million_tokens", self.output_cost_per_million_tokens),
        ):
            if not isfinite(amount) or amount < 0:
                raise ValueError(f"{field_name} must be a finite, non-negative number.")


@dataclass(frozen=True)
class UsageRecord:
    """One logical API call and only the usage/cost data actually available."""

    model_name: str
    company_name: Optional[str]
    input_tokens: Optional[int]
    output_tokens: Optional[int]
    total_tokens: Optional[int]
    estimated_cost_usd: Optional[float]
    request_attempts: int = 1


class CostTracker:
    """Aggregate provider-reported token usage and configured cost estimates."""

    def __init__(
        self, model_pricing: Optional[Mapping[str, ModelPricing]] = None
    ) -> None:
        self._model_pricing = dict(model_pricing or {})
        self._records: list[UsageRecord] = []

    @property
    def records(self) -> tuple[UsageRecord, ...]:
        """Return the recorded API requests in insertion order."""
        return tuple(self._records)

    def set_model_pricing(self, model_name: str, pricing: ModelPricing) -> None:
        """Configure or replace the USD token rates for a model."""
        if not model_name.strip():
            raise ValueError("model_name must not be empty.")
        self._model_pricing[model_name.strip()] = pricing

    def record_request(
        self,
        response: Optional[LLMResponse] = None,
        model_name: Optional[str] = None,
        company_name: Optional[str] = None,
        request_attempts: Optional[int] = None,
    ) -> UsageRecord:
        """Record one logical API call and its physical request attempts.

        Provider-reported usage is attached only when a response is available.
        For a failed call, omit ``response`` and provide the requested model and
        the number of attempts made.
        """
        actual_model = response.model if response is not None else model_name
        if actual_model is None or not actual_model.strip():
            raise ValueError("A model name is required to record an API request.")
        actual_model = actual_model.strip()
        if response is not None:
            actual_attempts = response.request_attempts
        else:
            actual_attempts = request_attempts if request_attempts is not None else 1
        _validate_request_attempts(actual_attempts)

        input_tokens = response.prompt_tokens if response is not None else None
        output_tokens = response.completion_tokens if response is not None else None
        total_tokens = response.total_tokens if response is not None else None
        _validate_token_count("input_tokens", input_tokens)
        _validate_token_count("output_tokens", output_tokens)
        _validate_token_count("total_tokens", total_tokens)

        normalized_company = company_name.strip() if company_name else None
        if normalized_company == "":
            normalized_company = None

        pricing = self._model_pricing.get(actual_model)
        estimated_cost = None
        if (
            pricing is not None
            and input_tokens is not None
            and output_tokens is not None
        ):
            estimated_cost = (
                input_tokens * pricing.input_cost_per_million_tokens
                + output_tokens * pricing.output_cost_per_million_tokens
            ) / 1_000_000

        record = UsageRecord(
            model_name=actual_model,
            company_name=normalized_company,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            total_tokens=total_tokens,
            estimated_cost_usd=estimated_cost,
            request_attempts=actual_attempts,
        )
        self._records.append(record)
        return record

    def summary(self) -> dict[str, object]:
        """Return aggregate usage, cost coverage, and company-level totals."""
        company_records: dict[str, list[UsageRecord]] = {}
        unassigned_records: list[UsageRecord] = []
        for record in self._records:
            if record.company_name is None:
                unassigned_records.append(record)
            else:
                company_records.setdefault(record.company_name, []).append(record)

        summary = _summarize_records(self._records)
        summary["per_company"] = {
            company: _summarize_records(records)
            for company, records in sorted(company_records.items())
        }
        summary["unassigned"] = _summarize_records(unassigned_records)
        return summary


def _validate_token_count(name: str, value: Optional[int]) -> None:
    if value is not None and (
        isinstance(value, bool) or not isinstance(value, int) or value < 0
    ):
        raise ValueError(f"{name} must be a non-negative integer or None.")


def _validate_request_attempts(value: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError("request_attempts must be a positive integer.")


def _summarize_records(records: list[UsageRecord]) -> dict[str, object]:
    logical_request_count = len(records)
    request_count = sum(record.request_attempts for record in records)
    reported_input_tokens = [
        record.input_tokens for record in records if record.input_tokens is not None
    ]
    reported_output_tokens = [
        record.output_tokens for record in records if record.output_tokens is not None
    ]
    reported_total_tokens = [
        record.total_tokens for record in records if record.total_tokens is not None
    ]
    priced_requests = [
        record.estimated_cost_usd
        for record in records
        if record.estimated_cost_usd is not None
    ]
    requests_with_usage = sum(
        record.input_tokens is not None
        or record.output_tokens is not None
        or record.total_tokens is not None
        for record in records
    )
    complete_usage_requests = sum(
        record.input_tokens is not None
        and record.output_tokens is not None
        and record.total_tokens is not None
        for record in records
    )
    cost_is_complete = len(priced_requests) == request_count

    return {
        "api_request_count": request_count,
        "logical_api_call_count": logical_request_count,
        "input_tokens": sum(reported_input_tokens) if reported_input_tokens else None,
        "output_tokens": (
            sum(reported_output_tokens) if reported_output_tokens else None
        ),
        "total_tokens": (
            sum(reported_total_tokens) if reported_total_tokens else None
        ),
        "requests_with_usage": requests_with_usage,
        "requests_without_usage": request_count - requests_with_usage,
        "requests_with_complete_usage": complete_usage_requests,
        "usage_complete": complete_usage_requests == request_count,
        "estimated_api_cost_usd": (
            sum(priced_requests) if cost_is_complete else None
        ),
        "available_cost_estimates_usd": sum(priced_requests),
        "requests_with_cost_estimate": len(priced_requests),
        "requests_without_cost_estimate": request_count - len(priced_requests),
        "cost_estimates_complete": cost_is_complete,
    }

def main() -> None:
    """Print a sample usage summary when this module is run directly."""
    tracker = CostTracker(
        {
            "sample-model": ModelPricing(
                0.50,
                1.00,
            )
        }
    )
    sample_response = LLMResponse(
        content="sample",
        model="sample-model",
        prompt_tokens=1_000,
        completion_tokens=500,
        total_tokens=1_500,
    )
    tracker.record_request(sample_response, company_name="Postman")
    tracker.record_request(model_name="unpriced-model", company_name="Supabase")
    print(tracker.summary())


if __name__ == "__main__":
    main()