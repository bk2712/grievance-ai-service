"""Pydantic v2 schemas for the /api/v1/analyze contract."""
from __future__ import annotations

from enum import Enum
from typing import Annotated

from pydantic import AnyHttpUrl, BaseModel, ConfigDict, Field


class Department(str, Enum):
    REVENUE = "REVENUE"
    HEALTH = "HEALTH"
    EDUCATION = "EDUCATION"
    PUBLIC_WORKS = "PUBLIC_WORKS"
    POLICE = "POLICE"
    TRANSPORT = "TRANSPORT"
    WATER = "WATER"
    SANITATION = "SANITATION"
    ELECTRICITY = "ELECTRICITY"
    OTHER = "OTHER"


class Priority(str, Enum):
    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"
    CRITICAL = "CRITICAL"


class Sentiment(str, Enum):
    POSITIVE = "POSITIVE"
    NEUTRAL = "NEUTRAL"
    NEGATIVE = "NEGATIVE"


class AnalyzeRequest(BaseModel):
    """Payload sent from the Spring backend after a citizen submits a complaint."""

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "examples": [
                {
                    "grievanceId": "7a8b7c9d-1234-4abc-9def-000000000001",
                    "title": "Sewage overflow on Gandhi Road",
                    "description": (
                        "The main manhole near the bus stand has been overflowing for "
                        "three days. The smell is unbearable and children walk through "
                        "it on the way to school. Please send sanitation urgently."
                    ),
                    "imageUrl": "https://res.cloudinary.com/example/image/upload/v1/sewage.jpg",
                }
            ]
        },
    )

    grievance_id: Annotated[str, Field(alias="grievanceId", min_length=1, max_length=128)]
    title: Annotated[str, Field(min_length=1, max_length=512)]
    description: Annotated[str, Field(min_length=1, max_length=8000)]
    image_url: Annotated[AnyHttpUrl | None, Field(alias="imageUrl", default=None)]


class AnalyzeResponse(BaseModel):
    """Classification result returned to the Spring backend."""

    model_config = ConfigDict(
        populate_by_name=True,
        json_schema_extra={
            "examples": [
                {
                    "suggestedDepartment": "SANITATION",
                    "suggestedPriority": "HIGH",
                    "sentiment": "NEGATIVE",
                    "summary": (
                        "A manhole near the Gandhi Road bus stand has been "
                        "overflowing for three days, posing a health risk."
                    ),
                    "confidence": 0.87,
                }
            ]
        },
    )

    suggested_department: Annotated[Department, Field(alias="suggestedDepartment")]
    suggested_priority: Annotated[Priority, Field(alias="suggestedPriority")]
    sentiment: Sentiment
    summary: Annotated[str, Field(min_length=1, max_length=1024)]
    confidence: Annotated[float, Field(ge=0.0, le=1.0)]


class ProblemDetail(BaseModel):
    """RFC 7807-ish error body returned by exception handlers."""

    type: str = "about:blank"
    title: str
    status: int
    detail: str | None = None
    instance: str | None = None
    request_id: str | None = None
