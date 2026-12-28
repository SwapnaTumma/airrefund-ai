"""30 cases with hand-written expected answers. Imported by the tests and run_eval.py."""

_T = {"original_departure": "2027-01-15T10:00", "original_arrival": "2027-01-15T13:00"}
_SAME = {"airport_changed": False, "more_connections": False, "downgraded": False}
_NONE = {"traveled": "no", "new_flight": "declined", "credit": "not_offered"}


def _change(dep, arr, trip="domestic", **extra):
    day = "2027-01-15T"
    return {"event": "airline_changed", "trip_type": trip, **_T, "new_departure": day + dep,
            "new_arrival": day + arr, **_SAME, **_NONE, **extra}


def _cancel(**extra):
    return {"event": "airline_cancelled", "trip_type": "domestic", **_NONE, **extra}


E, N, M, H = ("POTENTIALLY_ELIGIBLE", "NOT_ELIGIBLE_UNDER_CHECKED_RULES",
              "NEED_MORE_INFORMATION", "HUMAN_REVIEW_REQUIRED")

CASES = [
    ("cancelled, alternative declined", _cancel(), E),
    ("cancelled, nothing offered", _cancel(new_flight="not_offered"), E),
    ("cancelled, not answered yet", _cancel(new_flight="undecided", credit="undecided"), E),
    ("cancelled, new flight accepted", _cancel(new_flight="accepted"), N),
    ("cancelled, credit accepted", _cancel(credit="accepted"), N),
    ("cancelled, traveled on replacement", _cancel(new_flight="accepted", traveled="yes"), N),
    ("cancelled, bought from agency", _cancel(seller="third_party"), E),
    ("cancelled, response unknown", _cancel(new_flight=None), M),
    ("cancelled, credit answer unknown", _cancel(credit=None), M),
    ("cancelled, part of trip used", _cancel(traveled="partly"), H),
    ("cancelled but says they flew with no replacement", _cancel(new_flight="declined", traveled="yes"), H),
    ("domestic, arrives exactly 3h late", _change("10:00", "16:00"), E),
    ("domestic, arrives 2h59 late", _change("10:00", "15:59"), N),
    ("domestic, arrives 4h30 late", _change("14:30", "17:30"), E),
    ("domestic, leaves 3h early", _change("07:00", "10:00"), E),
    ("domestic, leaves 2h early", _change("08:00", "11:00"), N),
    ("domestic, leaves 3h late but lands under 3h late (Delta rule only)", _change("13:00", "15:50"), E),
    ("international, arrives 5h late", _change("15:00", "18:00", "international"), N),
    ("international, arrives exactly 6h late", _change("16:00", "19:00", "international"), E),
    ("4h late, trip type unknown", _change("14:00", "17:00", None), M),
    ("1h late, trip type unknown", _change("11:00", "14:00", None), N),
    ("7h late, trip type unknown", _change("17:00", "20:00", None), E),
    ("small delay but different airport", _change("10:30", "13:30", airport_changed=True), E),
    ("small delay but extra connection", _change("10:30", "13:30", more_connections=True), E),
    ("downgraded and flew anyway", _change("10:00", "13:00", downgraded=True, new_flight="accepted", traveled="yes"), H),
    ("only the flight number changed", {**_change("10:00", "13:00"), "event": "only_renumbered"}, H),
    ("passenger cancelled within 24h, bought from Delta",
     {"event": "passenger_cancelled", "within_24h_of_booking": True, "seller": "delta", "refundable_ticket": False}, E),
    ("passenger cancelled non-refundable ticket later",
     {"event": "passenger_cancelled", "within_24h_of_booking": False, "seller": "delta", "refundable_ticket": False}, N),
    ("cancelled, trip outside the U.S.", _cancel(trip_type="outside_us"), H),
    ("no details at all", {}, M),
]

QUESTIONS = [
    ("Can they give me a voucher instead of money?", "DOT-VOUCHER"),
    ("How many days until I get my refund on a credit card?", "DOT-DEADLINE"),
    ("I booked on Expedia, who pays me back?", "DOT-AGENT"),
    ("They moved me from first class to economy", "DOT-CHANGE-OTHER"),
    ("My suitcase arrived a day late", "DOT-BAGS"),
    ("I booked this morning and changed my mind", "DELTA-24H"),
    ("Only my flight number is different", "DOT-RENUMBERED"),
    ("I never replied to the airline's offer", "DOT-AUTOMATIC"),
    ("The new plane cannot take my wheelchair", "DOT-ACCESS"),
    ("How many hours late counts as significant?", "DOT-CHANGE"),
    ("How long is a Delta eCredit valid?", "DELTA-OPTIONS"),
    ("Will the money go back to my original payment method?", "DOT-FORM"),
]
