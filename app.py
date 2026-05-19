# =========================================================
# CONCRETE COMPRESSIVE STRENGTH PREDICTION APP
# =========================================================

import streamlit as st
import pandas as pd
import numpy as np
import joblib


# =========================================================
# PAGE SETTINGS
# =========================================================

st.set_page_config(

    page_title="Concrete Strength Prediction",

    layout="centered"
)


# =========================================================
# LOAD MODEL
# =========================================================

model = joblib.load(
    "concrete_strength_model.pkl"
)

model_columns = joblib.load(
    "model_columns.pkl"
)


# =========================================================
# TITLE
# =========================================================

st.title(
    "Concrete Compressive Strength Prediction"
)

st.write(
    "Enter concrete mix values below"
)


# =========================================================
# USER INPUTS
# =========================================================

st.subheader("Input Parameters")


cement = st.number_input(
    "Cement",
    min_value=0.0,
    value=300.0
)

water = st.number_input(
    "Water",
    min_value=0.0,
    value=180.0
)

fly_ash_qty = st.number_input(
    "Fly Ash Quantity",
    min_value=0.0,
    value=0.0
)

silica_fume = st.number_input(
    "Silica Fume",
    min_value=0.0,
    value=0.0
)

sand_qty = st.number_input(
    "Sand Quantity",
    min_value=0.0,
    value=700.0
)

nca_qty = st.number_input(
    "NCA Quantity",
    min_value=0.0,
    value=900.0
)

rca_qty = st.number_input(
    "RCA Quantity",
    min_value=0.0,
    value=0.0
)

admixture = st.number_input(
    "Admixture",
    min_value=0.0,
    value=5.0
)

age_days = st.number_input(
    "Age (Days)",
    min_value=1,
    value=28
)


# =========================================================
# CREATE INPUT DATAFRAME
# =========================================================

input_data = {

    'Cement': cement,

    'Water': water,

    'W_C': water / (cement + 1e-6),

    'Fly_Ash_Qty': fly_ash_qty,

    'Fly_Ash_SG': 0,

    'Sand_Qty': sand_qty,

    'Sand_WA': 0,

    'Sand_SG': 0,

    'NCA_Qty': nca_qty,

    'NCA_WA': 0,

    'NCA_SG': 0,

    'RCA_Qty': rca_qty,

    'RCA_SG': 0,

    'RCA_WA': 0,

    'Silica_Fume': silica_fume,

    'Admixture': admixture,

    'Age_Days': age_days
}


input_df = pd.DataFrame(
    [input_data]
)


# =========================================================
# FEATURE ENGINEERING
# =========================================================

eps = 1e-6


# Water Cement Ratio
input_df['Water_Cement_Ratio'] = (

    input_df['Water'] /

    (input_df['Cement'] + eps)
)


# Total Binder
input_df['Total_Binder'] = (

    input_df['Cement'] +

    input_df['Fly_Ash_Qty'] +

    input_df['Silica_Fume']
)


# Total Aggregate
input_df['Total_Aggregate'] = (

    input_df['NCA_Qty'] +

    input_df['RCA_Qty'] +

    input_df['Sand_Qty']
)


# Aggregate Binder Ratio
input_df['Agg_Binder_Ratio'] = (

    input_df['Total_Aggregate'] /

    (input_df['Total_Binder'] + eps)
)


# Binder Water Ratio
input_df['Binder_Water_Ratio'] = (

    input_df['Total_Binder'] /

    (input_df['Water'] + eps)
)


# Log Age
input_df['Log_Age'] = np.log1p(
    input_df['Age_Days']
)


# Sqrt Age
input_df['Sqrt_Age'] = np.sqrt(
    input_df['Age_Days']
)


# =========================================================
# MATCH TRAINING COLUMNS
# =========================================================

for col in model_columns:

    if col not in input_df.columns:

        input_df[col] = 0


input_df = input_df[
    model_columns
]


# =========================================================
# PREDICT BUTTON
# =========================================================

if st.button("Predict Strength"):


    prediction = model.predict(
        input_df
    )[0]


    st.success(

        f"Predicted Concrete Strength: "

        f"{prediction:.2f} MPa"
    )


    st.balloons()


# =========================================================
# FOOTER
# =========================================================

st.write("---")

st.write(
    "Machine Learning Based Concrete Strength Prediction System"
)