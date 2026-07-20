"""Streamlit UI.  Run:  streamlit run app.py"""
import streamlit as st
from predict import predict
st.set_page_config(page_title="Student Performance Predictor", page_icon="🎓")
st.title("🎓 Student Performance Predictor")
st.caption("Educational decision-support prototype. Predictions are estimates only and must not be the sole basis for grading.")
with st.sidebar:
    st.header("Student details")
    att = st.slider("Attendance (%)", 40, 100, 78); sh = st.slider("Study hours per day", 0.0, 9.0, 2.5, 0.1)
    pm = st.slider("Previous marks", 0, 100, 60); asg = st.slider("Assignment score", 0, 100, 60)
    sl = st.slider("Sleep hours", 4.0, 9.0, 7.0, 0.1); par = st.slider("Class participation (1-10)", 1, 10, 6)
    sup = st.selectbox("Parental support", [0, 1, 2], index=1, format_func=lambda v: ["Low", "Medium", "High"][v])
if st.button("Predict", type="primary"):
    cat, marks, probs = predict(att, sh, pm, asg, sl, par, sup)
    st.subheader(f"Predicted category: {cat}"); st.metric("Estimated final marks", f"{marks:.1f} / 100")
    st.bar_chart(probs)
    if cat == "At-Risk": st.warning("This student may benefit from additional academic support.")
