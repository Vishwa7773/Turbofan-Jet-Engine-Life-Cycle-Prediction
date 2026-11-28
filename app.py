import streamlit as st
import tensorflow as tf
import pickle
import numpy as np
import pandas as pd


@st.cache_resource
def load_model():
    model=tf.keras.models.load_model('models/stacked_lstm_rul.keras')
    with open('models/rul_scaler.pkl','rb') as file:
        scaler=pickle.load(file)

    return model,scaler

model,scaler=load_model()

st.set_page_config(
    page_title="Jet Engine Life Cycle",
    page_icon="J",
    layout='wide'
)

st.title("Jet Engine Lifecycle Prediction")
st.subheader("Turbofan Jet engine lifecycle prediction using LSTM architecture")

st.write("This is a Deep Learning project aimed to predict the remaining lifecycles of a turbofan jet engine"
         "The architecture used for prediction is LSTM(Long-Short Term Memory).")
