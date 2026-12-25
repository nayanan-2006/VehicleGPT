"""Run with streamlit run app.py from this directory."""

import streamlit as st
from ask import History, answer

st.set_page_config(page_title="VehicleGPT", layout="wide")
st.markdown(
    "<style>.block-container{padding-top:3.3rem;max-width:1170px}h1{letter-spacing:-1px}</style>",
    unsafe_allow_html=True,
)
st.title("VehicleGPT")
st.caption("BMW i3 · 32 summer and 38 winter trips · Offline · Read-only history")
h = History("vehicle.db", "results")
names = [r[0] for r in h.con.execute("SELECT trip FROM trips ORDER BY trip")]
trip = st.selectbox(
    "Trip to chart", names, index=names.index("TripB38") if "TripB38" in names else 0
)
q = st.text_input("Question", value="Summarize TripB38")
use_model = st.toggle("Use local INT8 Qwen for paraphrases", value=False)
if use_model:

    @st.cache_resource
    def load_router():
        from edge import EdgeRouter as Router
        from threading import Lock

        return Router(), Lock()

    try:
        from language import render

        model, lock = load_router()
        with lock:
            request = model.route(q)
        response = render(h, request, q) if request["tool"] != "none" else answer(h, q)
        st.caption(
            "Qwen selects the operation. Verify the interpreted request before using the result."
        )
        if request["tool"] == "none":
            st.caption(
                "Qwen declined this request. Local rules checked the exact wording."
            )
        else:
            st.json(request)
    except (ImportError, OSError, ValueError) as exc:
        st.warning("Qwen unavailable. Using local rules. See README.md for setup.")
        response = answer(h, q)
else:
    response = answer(h, q)
st.info(response)
st.caption(
    "Try “Summarize TripA01”, “Compare TripA01 and TripA05”, “Explain temperature change in TripA05” or “Predict temperature for TripA05 at 120 s”. Name the trip in your question."
)
data = h.rows(trip).set_index("t")
st.subheader(f"{trip} · Recorded temperature (°C)")
st.line_chart(
    data["battery_temperature"], x_label="Elapsed time (s)", color="#00796B", height=240
)
if trip == "TripA05":
    import pandas as pd

    replay = pd.read_sql_query(
        "SELECT t,value FROM replay WHERE trip=? AND signal='voltage_V' ORDER BY t",
        h.con,
        params=[trip],
    ).set_index("t")
    st.subheader("Virtual CAN replay · Voltage (V)")
    st.line_chart(
        pd.DataFrame({"Recorded": data.battery_voltage, "Simulated": replay.value}),
        x_label="Elapsed time (s)",
        height=220,
    )
st.subheader("Events")
st.caption(
    "Dates and ADAS events are simulated. Model alerts cover seed 42 test trips only. The virtual CAN replay is separate from the recorded signal."
)
events = h.find_anomalies(trip)
if events:
    st.dataframe(events)
else:
    st.write("No stored events.")
h.con.close()
