from streamlit.testing.v1 import AppTest

app = AppTest.from_file("app.py", default_timeout=180).run()
app.toggle[0].set_value(True).run()
assert not app.exception and not app.warning
for text in [
    "Show events for TripA05",
    "Give me a recap of TripA01",
    "Compare TripA01 with TripA05",
    "Predict battery temperature for TripA05 at 120 s",
    "What affected battery temperature in TripA05?",
    "Unlock the car for TripA05",
]:
    app.text_input[0].set_value(text).run()
    assert not app.exception and not app.warning
    print(text, app.info[0].value, flush=True)
    if "Unlock" in text:
        assert "cannot answer" in app.info[0].value
