import streamlit as st

st.set_page_config(
    page_title="Jet Engine Life Cycle",
    page_icon="J",
    layout='wide'
)

st.title("Jet Engine Lifecycle Prediction")
st.subheader("Turbofan Jet engine lifecycle prediction using LSTM architecture")

st.write("THis is a Deep Learning project aimed to predict the remaining lifecycles of a turbofan jet engine"
         "The architecture used for prediction is LSTM(Long-Short Term Memory).")