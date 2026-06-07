import streamlit as st
import torch
import numpy as np

from model import LSTMAttention

# Load model
model = LSTMAttention(input_dim=9)
model.load_state_dict(
    torch.load("load_forecaster.pth",
               map_location="cpu")
)
model.eval()

st.title("Load Forecasting System")

temp = st.number_input("Temperature")
humidity = st.number_input("Humidity")
rainfall = st.number_input("Rainfall")
solar = st.number_input("Solar Irradiance")

day = st.number_input("Day Of Week")
hour = st.number_input("Hour")
month = st.number_input("Month")
season = st.number_input("Season")
event = st.number_input("Public Event")

if st.button("Predict"):

    sample = np.array([
        [temp, humidity, rainfall,
         solar, day, hour,
         month, season, event]
    ])

    st.write(
        "Prediction pipeline will run here"
    )