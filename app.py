import streamlit as st
import pandas as pd
import pickle
import os
import base64


# -------------------------------
# Load models safely
# -------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

model = pickle.load(open(os.path.join(BASE_DIR, "model.pkl"), "rb"))
encoder = pickle.load(open(os.path.join(BASE_DIR, "encoder.pkl"), "rb"))
scaler = pickle.load(open(os.path.join(BASE_DIR, "scaler.pkl"), "rb"))

#st.image("House_rent.png",caption="My Image", use_container_width=True)



# -------------------------------
# Page configuration
# -------------------------------
st.set_page_config(
    page_title="House Rent Prediction",
    page_icon="🏠",
    layout="centered"
)

st.title("🏠 House Rent Prediction App")
st.write("Predict monthly house rent based on property details")

# -------------------------------
# Input fields
# -------------------------------
bhk = st.number_input("BHK", min_value=1, max_value=10, value=3)
size = st.number_input("Size (sq.ft)", min_value=300, max_value=10000, value=2500)

area_type = st.selectbox(
    "Area Type",
    ["Super built-up  Area", "Built-up  Area", "Carpet  Area"]
)

city = st.selectbox(
    "City",
    ["Bangalore", "Chennai", "Delhi", "Hyderabad", "Kolkata", "Mumbai"]
)

area_locality = st.text_input("Area Locality", "Banjara Hills")

furnishing = st.selectbox(
    "Furnishing Status",
    ["Unfurnished", "Semi-Furnished", "Furnished"]
)

tenant = st.selectbox(
    "Tenant Preferred",
    ["Family", "Bachelors", "Bachelors/Family"]
)

bathroom = st.number_input("Number of Bathrooms", min_value=1, max_value=10, value=2)

contact = st.selectbox(
    "Point of Contact",
    ["Contact Owner", "Contact Agent", "Contact Builder"]
)

floor = st.text_input("Floor (e.g., 1 out of 3)", "1 out of 3")
total_floors = st.number_input("Total Floors", min_value=1, max_value=50, value=3)
posted_on = st.date_input("Posted On")

# -------------------------------
# Prediction
# -------------------------------
if st.button("🔍 Predict Rent"):

    input_data = pd.DataFrame({
        'BHK': [bhk],
        'Size': [size],
        'Area Type': [area_type],
        'Area Locality': [area_locality],
        'City': [city],
        'Furnishing Status': [furnishing],
        'Tenant Preferred': [tenant],
        'Bathroom': [bathroom],
        'Point of Contact': [contact],
        'Floor': [floor],
        'Total Floors': [total_floors],
        'Posted On': [posted_on.strftime("%Y-%m-%d")]
    })

    # Ensure column order matches training
    input_data = input_data.reindex(
        columns=encoder.feature_names_in_,
        fill_value="Unknown"
    )

    encoded_data = encoder.transform(input_data)
    scaled_data = scaler.transform(encoded_data)
    prediction = model.predict(scaled_data)

    st.success(f"💰 Predicted Monthly Rent: ₹ {prediction[0]:,.2f}")
