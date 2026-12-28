"""The refund decision. Plain Python on purpose: same facts, same answer, every time.

The agent calls this as a tool. No LLM output can change what it returns.
Every reason names the policy section it comes from.
"""
from datetime import datetime, timedelta
from typing import Optional

from .models import Assessment, FlightFacts, Reason

RULE_VERSION = "US_DELTA_2026_12_27"
LIMIT_MINUTES = {"domestic": 180, "international": 360}

ASK = {
    "event": "What happened: did the airline cancel or change the flight, or did you cancel it?",
    "trip_type": "Is the trip domestic (within the U.S.) or international?",
    "times": "What were the original and new departure and arrival times?",
    "airport_changed": "Did the departure or arrival airport change?",
    "more_connections": "Does the new itinerary have more connections?",
    "downgraded": "Were you moved to a lower cabin?",
    "traveled": "Did you take the flight or its replacement?",
    "new_flight": "Did you accept or decline the new flight or new times?",
    "credit": "Did you accept or decline any travel credit or voucher?",
    "within_24h_of_booking": "Did you cancel within 24 hours of booking?",
    "refundable_ticket": "Was it a refundable ticket?",
    "seller": "Did you buy from Delta or from another site or agency?",
}


def _shift(old: Optional[datetime], new: Optional[datetime]) -> Optional[int]:
    """Minutes later (+) or earlier (-). Both times are local to the same airport."""
    return None if old is None or new is None else round((new - old).total_seconds() / 60)


def check_refund(f: FlightFacts) -> Assessment:
    dep = _shift(f.original_departure, f.new_departure)
    arr = _shift(f.original_arrival, f.new_arrival)

    def result(status, reasons, missing=(), steps=()):
        return Assessment(
            status=status, reasons=reasons, missing=[ASK[m] for m in missing],
            next_steps=list(steps), departure_shift_minutes=dep,
            arrival_shift_minutes=arr, rule_version=RULE_VERSION,
        )

    def review(code, text, *sources):
        return result("HUMAN_REVIEW_REQUIRED", [Reason(code=code, text=text, source_ids=list(sources))],
                      steps=["Ask the airline, or DOT's Office of Aviation Consumer Protection, to look at this case."])

    def no(code, text, *sources):
        return result("NOT_ELIGIBLE_UNDER_CHECKED_RULES", [Reason(code=code, text=text, source_ids=list(sources))],
                      steps=["You can still ask the airline. This tool checks only the listed DOT and Delta rules."])

    def need(*fields, source="DOT-REFUND"):
        return result("NEED_MORE_INFORMATION",
                      [Reason(code="MISSING_FACTS", text="Some facts the rules depend on are missing.", source_ids=[source])],
                      missing=fields)

    # 1. Contradictions and cases these rules do not cover
    if f.traveled == "yes" and f.event == "airline_cancelled" and f.new_flight in ("not_offered", "declined"):
        return review("CONFLICTING_FACTS", "You said the flight was cancelled and you did not take another, but also that you traveled.", "DOT-REFUND")
    for d, a in ((f.original_departure, f.original_arrival), (f.new_departure, f.new_arrival)):
        if d and a and not (-timedelta(hours=24) <= a - d <= timedelta(hours=72)):
            return review("CONFLICTING_TIMES", "The departure and arrival times do not fit together.", "DOT-CHANGE")
    if f.trip_type == "outside_us":
        return review("OUTSIDE_US", "The trip does not touch the U.S., so these U.S. rules may not apply.", "DOT-REFUND")
    if f.event is None:
        return need("event")

    # 2. The passenger's own decision to cancel
    if f.event == "passenger_cancelled":
        if f.within_24h_of_booking and f.seller == "delta":
            return _eligible(f, result, [Reason(code="WITHIN_24_HOURS", text="You bought from Delta and cancelled within 24 hours of booking.", source_ids=["DELTA-24H"])], dot_deadline=False)
        if f.refundable_ticket:
            return _eligible(f, result, [Reason(code="REFUNDABLE_TICKET", text="You cancelled a refundable ticket.", source_ids=["DELTA-REFUNDABLE"])], dot_deadline=False)
        unknown = [n for n in ("within_24h_of_booking", "refundable_ticket") if getattr(f, n) is None]
        if f.within_24h_of_booking and f.seller is None:
            unknown.append("seller")
        if unknown:
            return need(*unknown, source="DELTA-24H")
        if f.within_24h_of_booking:
            return review("24H_THIRD_PARTY", "You cancelled within 24 hours, but bought from another seller whose own terms apply.", "DELTA-24H", "DELTA-THIRD-PARTY")
        return no("VOLUNTARY_CANCELLATION", "You cancelled a non-refundable ticket more than 24 hours after booking.", "DELTA-NO-REFUND")

    if f.event == "no_disruption":
        return no("NO_DISRUPTION", "The airline did not cancel or change the flight.", "DELTA-NO-REFUND")

    # 3. The passenger already used the ticket or took something instead
    if f.traveled == "partly":
        return review("PARTLY_USED", "Part of the ticket was used, so the amount owed needs a person to check it.", "DELTA-OPTIONS", "DOT-REFUND")
    if f.traveled == "yes":
        if f.downgraded:
            return review("TRAVELED_DOWNGRADED", "You traveled in a lower cabin. A fare difference may be owed, which these rules do not calculate.", "DOT-CHANGE-OTHER")
        return no("ALREADY_TRAVELED", "You used the ticket or the replacement flight.", "DOT-REFUND", "DELTA-NO-REFUND")
    if f.new_flight == "accepted":
        return no("ACCEPTED_NEW_FLIGHT", "You accepted the new flight or the new times.", "DOT-REFUND")
    if f.credit == "accepted":
        return no("ACCEPTED_CREDIT", "You accepted a travel credit instead of a refund.", "DOT-REFUND", "DOT-VOUCHER")

    # 4. Is the disruption big enough?
    reasons: list[Reason] = []
    if f.event == "airline_cancelled":
        reasons.append(Reason(code="AIRLINE_CANCELLED", text="The airline cancelled your flight.", source_ids=["DOT-CANCELLED", "DOT-REFUND"]))
    else:
        reasons = _significant_changes(f, dep, arr)
        if not reasons:
            if f.accessibility_affected:
                return review("ACCESSIBILITY", "The change removed an accessibility feature or altered your connections, and a separate rule covers that.", "DOT-ACCESS")
            if f.event == "only_renumbered":
                return review(
                    "RENUMBERED",
                    "Your flight ran under a new flight number without a significant change or delay. DOT has paused enforcement for this situation.",
                    "DOT-RENUMBERED",
                    "DOT-CHANGE",
                    "DOT-CHANGE-OTHER",
                )
            unknown = []
            shifts = [abs(s) for s in (dep, arr) if s is not None]
            if dep is None or arr is None:
                unknown.append("times")
            if f.trip_type is None and (not shifts or max(shifts) >= LIMIT_MINUTES["domestic"]):
                unknown.append("trip_type")
            unknown += [n for n in ("airport_changed", "more_connections", "downgraded") if getattr(f, n) is None]
            if unknown:
                return need(*unknown, source="DOT-CHANGE")
            return no("CHANGE_TOO_SMALL", "The change is below the time limit, with no change of airport, extra connection or lower cabin.", "DOT-CHANGE", "DOT-CHANGE-OTHER", "DELTA-CHANGE")

    # 5. Big enough. Do we know how the passenger responded?
    unknown = [n for n in ("traveled", "new_flight", "credit") if getattr(f, n) is None]
    if unknown:
        return need(*unknown)
    if "DOT-REFUND" not in {s for r in reasons for s in r.source_ids}:
        reasons.append(Reason(code="NOTHING_ACCEPTED", text="You have not traveled or accepted a new flight or credit.", source_ids=["DOT-REFUND"]))
    return _eligible(f, result, reasons)


def _significant_changes(f: FlightFacts, dep: Optional[int], arr: Optional[int]) -> list[Reason]:
    # With an unknown trip type, only a shift past the higher limit is certain.
    limit = LIMIT_MINUTES.get(f.trip_type or "international", 360)
    hours = limit // 60
    found = []
    if dep is not None and dep <= -limit:
        found.append(Reason(code="LEAVES_EARLIER", text=f"The new departure is {hours} or more hours earlier.", source_ids=["DOT-CHANGE"]))
    if arr is not None and arr >= limit:
        found.append(Reason(code="ARRIVES_LATER", text=f"The new arrival is {hours} or more hours later.", source_ids=["DOT-CHANGE"]))
    for flag, code, text in (
        (f.airport_changed, "AIRPORT_CHANGED", "Your departure or arrival airport changed."),
        (f.more_connections, "MORE_CONNECTIONS", "The new itinerary has more connections."),
        (f.downgraded, "DOWNGRADED", "You were moved to a lower cabin."),
    ):
        if flag:
            found.append(Reason(code=code, text=text, source_ids=["DOT-CHANGE-OTHER"]))
    if not found and ((dep is not None and dep >= limit) or (arr is not None and arr <= -limit)):
        found.append(Reason(code="DELTA_ONLY_CHANGE", text=f"Delta's own policy counts any shift of {hours} or more hours, even though the DOT definition does not cover this one.", source_ids=["DELTA-CHANGE"]))
    return found


def _eligible(f, result, reasons, dot_deadline=True) -> Assessment:
    steps = []
    if "undecided" in (f.new_flight, f.credit):
        steps.append("If you want your money back, do not accept the new flight or a credit.")
    if f.seller == "third_party":
        steps.append("Check your card statement. If the travel site charged you, ask that company for the refund.")
        reasons = reasons + [Reason(code="THIRD_PARTY_SELLER", text="You bought from another seller, so that company may be the one that pays.", source_ids=["DOT-AGENT", "DELTA-THIRD-PARTY"])]
    else:
        steps.append("Request the refund from Delta at delta.com, and ask for the original form of payment.")
    # The 7/20-day limits come from the disruption rule, so do not quote them for voluntary cancellations.
    if dot_deadline and not any(r.code == "DELTA_ONLY_CHANGE" for r in reasons):
        text = {
            "credit_card": "For a credit card purchase, the refund is due within 7 business days.",
            "other": "For this payment method, the refund is due within 20 calendar days.",
            None: "The refund is due within 7 business days for a credit card, or 20 calendar days for other payment methods.",
        }[f.payment]
        reasons = reasons + [Reason(code="REFUND_DEADLINE", text=text, source_ids=["DOT-DEADLINE", "DOT-FORM"])]
    steps.append("Keep the airline's notice and your receipt.")
    return result("POTENTIALLY_ELIGIBLE", reasons, steps=steps)
