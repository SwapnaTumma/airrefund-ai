"""Data shapes shared by the whole app."""
from datetime import datetime
from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field

Status = Literal[
    "POTENTIALLY_ELIGIBLE",
    "NOT_ELIGIBLE_UNDER_CHECKED_RULES",
    "NEED_MORE_INFORMATION",
    "HUMAN_REVIEW_REQUIRED",
]
TripType = Literal["domestic", "international", "outside_us"]
Event = Literal[
    "airline_cancelled", "airline_changed", "only_renumbered", "passenger_cancelled", "no_disruption"
]
Offer = Literal["not_offered", "declined", "accepted", "undecided"]
Traveled = Literal["no", "yes", "partly"]
Payment = Literal["credit_card", "other"]
Seller = Literal["delta", "third_party"]


class FlightFacts(BaseModel):
    """What the passenger told us. None always means "we do not know"."""

    model_config = ConfigDict(extra="forbid")

    trip_type: Optional[TripType] = None
    event: Optional[Event] = None
    original_departure: Optional[datetime] = None
    new_departure: Optional[datetime] = None
    original_arrival: Optional[datetime] = None
    new_arrival: Optional[datetime] = None
    airport_changed: Optional[bool] = None
    more_connections: Optional[bool] = None
    downgraded: Optional[bool] = None
    accessibility_affected: Optional[bool] = None
    new_flight: Optional[Offer] = None
    credit: Optional[Offer] = None
    traveled: Optional[Traveled] = None
    payment: Optional[Payment] = None
    seller: Optional[Seller] = None
    within_24h_of_booking: Optional[bool] = None
    refundable_ticket: Optional[bool] = None


class Reason(BaseModel):
    code: str
    text: str
    source_ids: list[str]


class Assessment(BaseModel):
    status: Status
    reasons: list[Reason]
    missing: list[str] = Field(default_factory=list)
    next_steps: list[str] = Field(default_factory=list)
    departure_shift_minutes: Optional[int] = None
    arrival_shift_minutes: Optional[int] = None
    rule_version: str

    def source_ids(self) -> list[str]:
        return list(dict.fromkeys(s for r in self.reasons for s in r.source_ids))


# ---- Shapes the LLM must return (sent to Groq as strict JSON schemas) ----

class ExtractedFacts(BaseModel):
    """Same fields as FlightFacts, with times as text because JSON has no dates."""

    trip_type: Optional[TripType]
    event: Optional[Event]
    original_departure: Optional[str]
    new_departure: Optional[str]
    original_arrival: Optional[str]
    new_arrival: Optional[str]
    airport_changed: Optional[bool]
    more_connections: Optional[bool]
    downgraded: Optional[bool]
    accessibility_affected: Optional[bool]
    new_flight: Optional[Offer]
    credit: Optional[Offer]
    traveled: Optional[Traveled]
    payment: Optional[Payment]
    seller: Optional[Seller]
    within_24h_of_booking: Optional[bool]
    refundable_ticket: Optional[bool]


class Point(BaseModel):
    text: str
    source_ids: list[str]


class Explanation(BaseModel):
    status: Status
    summary: str
    points: list[Point]


class PolicyAnswer(BaseModel):
    answerable: bool
    answer: str
    source_ids: list[str]


class DirectVerdict(BaseModel):
    """Used only by the evaluation: the LLM deciding with no rules engine."""

    status: Status
