"""Request, response, and inventory schemas."""

from __future__ import annotations

from datetime import date
from typing import Literal

from pydantic import BaseModel, Field, field_validator, model_validator

InventoryType = Literal["display", "video", "ctv", "audio", "native", "newsletter"]

DEMO_BUCKETS = ("18-24", "25-34", "35-49", "50-64")


class Targeting(BaseModel):
    geos: list[str] = Field(default_factory=list, description="ISO 3166-1 alpha-2 country codes")
    demos: list[str] = Field(default_factory=list, description="Age buckets such as 25-34")
    interests: list[str] = Field(default_factory=list)

    @field_validator("geos")
    @classmethod
    def normalize_geos(cls, values: list[str]) -> list[str]:
        return [value.strip().upper() for value in values if value.strip()]

    @field_validator("demos", "interests")
    @classmethod
    def normalize_lower(cls, values: list[str]) -> list[str]:
        return [value.strip().lower() for value in values if value.strip()]


class AvailabilityWindow(BaseModel):
    start: date
    end: date

    @model_validator(mode="after")
    def validate_order(self) -> AvailabilityWindow:
        if self.end < self.start:
            raise ValueError("availability end must be on or after start")
        return self


class DiscoveryRequest(BaseModel):
    query: str = Field(min_length=3, max_length=2000)
    budget: float | None = Field(default=None, gt=0, description="Maximum estimated flight cost in USD")
    max_floor_price: float | None = Field(default=None, gt=0, description="Maximum floor CPM in USD")
    inventory_types: list[InventoryType] = Field(default_factory=list)
    targeting: Targeting = Field(default_factory=Targeting)
    availability: AvailabilityWindow | None = None
    limit: int = Field(default=5, ge=1, le=20)


class InventoryRecord(BaseModel):
    id: str
    name: str
    inventory_type: InventoryType
    publisher: str
    geos: list[str]
    demos: list[str]
    interests: list[str]
    floor_cpm: float = Field(gt=0)
    estimated_impressions: int = Field(gt=0)
    available_from: date
    available_to: date
    description: str
    formats: list[str] = Field(default_factory=list)
    brand_safety: str = "standard"

    @field_validator("geos")
    @classmethod
    def normalize_geos(cls, values: list[str]) -> list[str]:
        return [value.strip().upper() for value in values]

    @field_validator("demos", "interests")
    @classmethod
    def normalize_lower(cls, values: list[str]) -> list[str]:
        return [value.strip().lower() for value in values]

    @property
    def estimated_cost(self) -> float:
        return round(self.floor_cpm * self.estimated_impressions / 1000, 2)

    def document_text(self) -> str:
        return (
            f"{self.name}. {self.inventory_type} inventory from {self.publisher}. "
            f"Geos: {', '.join(self.geos)}. Demos: {', '.join(self.demos)}. "
            f"Interests: {', '.join(self.interests)}. Floor CPM {self.floor_cpm}. "
            f"Formats: {', '.join(self.formats)}. Brand safety: {self.brand_safety}. "
            f"{self.description}"
        )


class KnowledgeDocument(BaseModel):
    id: str
    title: str
    body: str
    tags: list[str] = Field(default_factory=list)

    def document_text(self) -> str:
        return f"{self.title}. {self.body} Tags: {', '.join(self.tags)}"


class FilteredItem(BaseModel):
    inventory_id: str
    name: str
    reasons: list[str]


class RankedOpportunity(BaseModel):
    inventory: InventoryRecord
    score: float = Field(ge=0, le=100)
    explanation: str
    matched_criteria: list[str]
    estimated_cost: float
    retrieval_score: float = 0.0


class DiscoveryResponse(BaseModel):
    request_id: str
    query: str
    opportunities: list[RankedOpportunity]
    filtered_out: list[FilteredItem]
    retrieval_notes: str
    model: str
    candidate_count: int


class HealthResponse(BaseModel):
    status: str
    store: str
    gemini: str
    embeddings: str
    inventory_count: int


class ErrorBody(BaseModel):
    code: str
    message: str


class ErrorResponse(BaseModel):
    error: ErrorBody
