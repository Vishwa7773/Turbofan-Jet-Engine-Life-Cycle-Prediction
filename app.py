import streamlit as st
import tensorflow as tf
import pickle
import numpy as np
import pandas as pd
import plotly.express as px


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

st.header("Engide Data Input")
st.write("Upload your .csv file containg the operation history"
         "of Turbofan jet engine")

file=st.file_uploader("Upload .csv here,the columns should maintain the order",type=["csv"])

if file is not None:
    engine_data=pd.read_csv(file)
    st.success("Data uploaded successfully")
    st.subheader("Uploaded data preview")
    st.dataframe(engine_data.head())
    st.write("Dataset shape :",engine_data.shape)

    expected_cols=scaler.feature_names_in_.tolist()
    engine_data.columns=expected_cols

    if engine_data.shape[1] != len(expected_cols):
        st.error(f"Expected 25 columns, but received {engine_data.shape[1]}")
    elif len(engine_data)<30:
        st.error("Please upload at least 30 operation cycles")
    elif engine_data[expected_cols].isnull().values.any():
        st.error("Data contains null values")
    elif not engine_data[expected_cols].apply(pd.to_numeric, errors="coerce").notnull().all().all():
        st.error("Data conatains non numeric values")
    else:
        st.success("Data validation complete!!")

        with st.spinner("Model is being fed...",show_time=True):
            engine_data[expected_cols]=engine_data[expected_cols].apply(pd.to_numeric,errors='coerce')
            engine_data=engine_data.sort_values("cycle")
            latest_data=engine_data.tail(30)
            input_data=latest_data[expected_cols]
            scaled=scaler.transform(input_data)
            input_seq=np.reshape(scaled,shape=(1,30,25))

            prediction=model.predict(input_seq)
            predicted_rul=prediction[0][0]

            st.metric("Predicted Remaining Useful Life is ",f"{predicted_rul:.2f} cycles")

        st.subheader("Engine Health Status")
        if predicted_rul>60:
            st.success("Engine in good condition!!")
        elif predicted_rul>=30:
            st.warning("Engine requires monitoring!!")
        else:
            st.error("Engine status critical, immediate action required!!")

        progress=float(max(0,min(predicted_rul/125,1)))
        st.subheader("Engine life pregress bar")
        st.progress(progress)
        st.caption(f"Estimated RUL: {predicted_rul:.2f} out of 125 cycles")

        st.subheader("Sensor Data Analysis")
        sensor_cols=expected_cols[4:]
        selected_cols=st.selectbox("Select Sensors",options=sensor_cols)

        with st.spinner("Plotting.....",show_time=True):
            try:
                fig=px.line(data_frame=engine_data,x="cycle",y=selected_cols,title=f"{selected_cols} Measurements Across Operating Cycles",
                    labels={"cycle": "Operating Cycle",selected_cols: "Sensor Measurement"})

                fig.update_layout(template="plotly_white",hovermode="x unified")
                st.plotly_chart(fig,use_container_width=True)
            except Exception as e:
                st.error(f"Not able to load plot due to {e}")
            