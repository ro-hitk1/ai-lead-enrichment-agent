from typing import Optional

from pydantic import BaseModel, Field


class Evidence(BaseModel):
    """A source and excerpt supporting an extracted company fact."""

    source_url: str = Field(description="URL of the page supporting the information.")
    supporting_text: str = Field(
        description="Text from the source that supports the information."
    )


class Leadership(BaseModel):
    """A company leader and the evidence supporting their details."""

    name: str = Field(description="Leader's name as stated by a source.")
    role: str = Field(description="Leader's role or title as stated by a source.")
    linkedin_url: Optional[str] = Field(
        default=None,
        description="Public LinkedIn profile URL, if available from a source.",
    )
    evidence: list[Evidence] = Field(
        default_factory=list,
        description="Evidence supporting this leader's name, role, or profile.",
    )
    confidence_score: float = Field(
        ge=0,
        le=1,
        description="Confidence in this leadership information, from 0 to 1.",
    )


class CompanyEnrichment(BaseModel):
    """Structured, evidence-backed enrichment data for one company."""

    company_name: Optional[str] = Field(
        default=None,
        description="Company name, or null when it could not be established.",
    )
    website: str = Field(description="Company website URL being researched.")
    company_overview: Optional[str] = Field(
        default=None,
        description="Brief company overview, or null when unavailable.",
    )
    industry: Optional[str] = Field(
        default=None,
        description="Company industry, or null when unavailable.",
    )
    products_and_services: list[str] = Field(
        default_factory=list,
        description="Products and services supported by the collected sources.",
    )
    target_customers: Optional[str] = Field(
        default=None,
        description="Target customer description, or null when unavailable.",
    )
    ideal_customer_profile: Optional[str] = Field(
        default=None,
        description="Ideal customer profile, or null when unavailable.",
    )
    public_emails: list[str] = Field(
        default_factory=list,
        description="Publicly listed business email addresses found in sources.",
    )
    leadership: list[Leadership] = Field(
        default_factory=list,
        description="Leadership details supported by evidence.",
    )
    sources: list[Evidence] = Field(
        default_factory=list,
        description="Source excerpts supporting company-level information.",
    )
    confidence_score: float = Field(
        ge=0,
        le=1,
        description="Overall confidence in this enrichment, from 0 to 1.",
    )
    status: str = Field(
        description="Outcome of processing this company, such as completed or failed."
    )
    errors: list[str] = Field(
        default_factory=list,
        description="Processing errors or limitations; empty when none occurred.",
    )