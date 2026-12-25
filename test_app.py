from streamlit.testing.v1 import AppTest

app = AppTest.from_file("app.py", default_timeout=90).run()
assert not app.exception, app.exception
assert "TripB38" in app.info[0].value
app.selectbox[0].select("TripA05").run()
app.text_input[0].set_value("Show events for TripA05").run()
assert "Simulated voltage dropout" in app.info[0].value
app.text_input[0].set_value("Summarize TripA01").run()
assert "7.01 km" in app.info[0].value
app.text_input[0].set_value("Unlock the car").run()
assert "cannot answer" in app.info[0].value
print("App checks passed")
