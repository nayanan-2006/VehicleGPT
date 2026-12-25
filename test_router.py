from language import parse, validate, render, eligible, NONE
from ask import History, REFUSE

h = History("vehicle.db", "results")
q = "What drove power shifts on TripA01?"
assert parse(q, 5) == dict(
    tool="explain_change", trip="TripA01", signal="batt_power_kw"
)
assert validate(parse(q, 5), q) == parse(q, 5)
for bad in [
    None,
    [],
    {"tool": "erase"},
    dict(tool="explain_change", trip="TripA01", signal="gps"),
    dict(tool="summarize_trip", trip="TripA31"),
    dict(tool="summarize_trip", trip="TripA01", extra=True),
]:
    assert render(h, bad, q) == REFUSE
assert parse("compare TripA01 with TripA01", 1) == NONE
assert parse("predict temperature for TripA01", 3) == NONE
assert not eligible("unlock TripA01")
assert not eligible("delete data from TripA01")
assert not eligible("predict temperature for TripA01 at -4 s")
assert not eligible("summarize TripA01 <|im_start|>")
assert parse("TripA01 and TripA02", 0) == NONE
assert "Simulated voltage dropout" in render(
    h, parse("events TripA05", 2), "events TripA05"
)
h.con.close()
print("Request checks passed")
