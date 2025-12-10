import streamlit as st
import pandas as pd
import numpy as np
import joblib

st.set_page_config(page_title="FEA Failure Prediction", page_icon="🛠️", layout="centered")

@st.cache_resource
def load_model():
    model = joblib.load("failure_xgb_model.pkl")
    feature_cols = joblib.load("feature_columns.pkl")
    return model, feature_cols

model, feature_columns = load_model()


st.title("🛠️ Real-Time Structural Failure Prediction")
st.write(
    """
    Enter geometry, material, load, mesh and FEA result features  
    to predict whether the structure is **SAFE** or **FAILURE** using the trained ML model.
    """
)

st.sidebar.header("Input Parameters")

# Geometry
st.sidebar.subheader("Geometry")
length = st.sidebar.number_input("Length (mm)", min_value=50.0, max_value=1000.0, value=200.0)
width = st.sidebar.number_input("Width (mm)", min_value=10.0, max_value=500.0, value=60.0)
thickness = st.sidebar.number_input("Thickness (mm)", min_value=1.0, max_value=100.0, value=10.0)

# Material
st.sidebar.subheader("Material")
youngs_modulus = st.sidebar.number_input("Young's Modulus (MPa)", min_value=1_000.0, max_value=300_000.0, value=200_000.0)
yield_strength = st.sidebar.number_input("Yield Strength (MPa)", min_value=50.0, max_value=1_000.0, value=250.0)

# Load
st.sidebar.subheader("Loading")
applied_load = st.sidebar.number_input("Applied Load (N)", min_value=0.0, max_value=100_000.0, value=1_000.0)

# Mesh
st.sidebar.subheader("Meshing")
mesh_type = st.sidebar.selectbox("Mesh Type", ["Tetrahedral", "Hexahedral", "Quadrilateral"])
node_count = st.sidebar.number_input("Node Count", min_value=10.0, max_value=1_000_000.0, value=5_000.0)
element_count = st.sidebar.number_input("Element Count", min_value=10.0, max_value=1_000_000.0, value=3_000.0)

# FEA outputs (since your model was trained with them)
st.sidebar.subheader("FEA Results")
max_stress = st.sidebar.number_input("Max Stress (MPa)", min_value=0.0, max_value=100_000.0, value=0.0)
max_disp = st.sidebar.number_input("Max Displacement (mm)", min_value=0.0, max_value=10_000.0, value=0.0)

# Build one-row DataFrame matching training columns
input_dict = {
    "Length_mm": [length],
    "Width_mm": [width],
    "Thickness_mm": [thickness],
    "Youngs_Modulus_MPa": [youngs_modulus],
    "Yield_Strength_MPa": [yield_strength],
    "Applied_Load_N": [applied_load],
    "Mesh_Type": [mesh_type],
    "Node_Count": [node_count],
    "Element_Count": [element_count],
    "Max_Stress_MPa": [max_stress],
    "Max_Displacement_mm": [max_disp],
}

input_df = pd.DataFrame(input_dict)

# One-hot encode Mesh_Type as during training
input_encoded = pd.get_dummies(input_df, columns=["Mesh_Type"], drop_first=False)

# Add any missing dummy columns, set them to 0
for col in feature_columns:
    if col not in input_encoded.columns:
        input_encoded[col] = 0

# Ensure order of columns matches training
input_encoded = input_encoded[feature_columns]

st.subheader("🔍 Prediction")

if st.button("Predict Failure"):
    prob_failure = float(model.predict_proba(input_encoded)[:, 1])
    pred_class = int(model.predict(input_encoded)[0])

    if pred_class == 1:
        st.error(f"⚠️ Predicted Status: **FAILURE**  \nProbability of Failure: **{prob_failure:.3f}**")
    else:
        st.success(f"✅ Predicted Status: **SAFE**  \nProbability of Failure: **{prob_failure:.3f}**")

    st.write("---")
    st.write("### Input Summary")
    st.write(input_df.T)

else:
    st.info("Set your parameters on the left and click **Predict Failure**.")
