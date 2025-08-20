import streamlit as st
import pandas as pd
import joblib

# Load trained models
rev_model = joblib.load("rev_model.pkl")
sub_model = joblib.load("sub_model.pkl")

st.title("📊 YouTube Revenue & Subscribers Prediction")

st.write("Enter video stats to predict estimated **Revenue** & **Subscribers**.")

# Inputs
views = st.number_input("Views", min_value=0, value=1000)
likes = st.number_input("Likes", min_value=0, value=100)
comments = st.number_input("Comments", min_value=0, value=50)
year = st.number_input("Year", min_value=2010, max_value=2030, value=2024)
month = st.slider("Month", 1, 12, 6)
day = st.slider("Day", 1, 31, 15)
hour = st.slider("Hour", 0, 23, 12)
is_weekend = st.selectbox("Is Weekend?", [0, 1])

# Prepare input
input_data = pd.DataFrame([{
    "Year": year,
    "Month": month,
    "Day": day,
    "Hour": hour,
    "Is_Weekend": is_weekend,
    "Views": views,
    "Likes": likes,
    "Comments": comments
}])

# Predictions
if st.button("Predict"):
    revenue = rev_model.predict(input_data)[0]
    subscribers = sub_model.predict(input_data)[0]

    st.success(f"💰 Estimated Revenue: ${revenue:.2f}")
    st.success(f"👥 Estimated Subscribers: {subscribers:.0f}")

import pandas as pd

# Example: user inputs
views = st.number_input("Enter Views")
likes = st.number_input("Enter Likes")
dislikes = st.number_input("Enter Dislikes")
new_comments = st.number_input("Enter New Comments")  # must match training

# Create input DataFrame with SAME column names as training
input_data = pd.DataFrame({
    "Views": [views],
    "Likes": [likes],
    "Dislikes": [dislikes],
    "New Comments": [new_comments]  # use same name
})
