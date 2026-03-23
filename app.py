import streamlit as st
import pandas as pd
import numpy as np
from statsmodels.formula.api import ols

# --- Page Config ---
st.set_page_config(page_title="Car Price Predictor", layout="wide")

@st.cache_data
def load_and_train():
    # Load data - Ensure Cardheko.csv is in the same folder
    df = pd.read_csv('Cardekho.csv')
    
    # Filter data based on your requirements
    df_clean = df[(df['year_m'] >= 2000) & (df['selling_price'] <= 800000)].copy()
    
    # Fit the OLS model
    # Note: 'Mileage' in your OLS formula must match the column name in the CSV
    model = ols('selling_price ~ year_m + Mileage + seller_type + owner', data=df_clean).fit()
    
    return model

# Initialize Model
try:
    model = load_and_train()
except Exception as e:
    st.error(f"Error loading data or training model: {e}")
    st.stop()

# --- Sidebar Inputs ---
st.sidebar.header("Car Specifications")

# Year and Mileage Constraints
year_m = st.sidebar.slider("Manufacturing Year", 2000, 2020, 2015)
mileage = st.sidebar.number_input("Mileage (kmpl)", min_value=0.0, max_value=30.0, value=18.0)

# Exact Text Dropdowns
seller_type = st.sidebar.selectbox(
    "Seller Type", 
    ["Individual", "Dealer"]
)

owner = st.sidebar.selectbox(
    "Owner Type", 
    ["First Owner", "Second Owner", "Third Owner"]
)

# --- Main Page UI ---
st.title("🚗 Car Price Prediction")
st.markdown("---")

# Create input dataframe for prediction
# Column names must match the names used in the 'ols' formula exactly
input_data = pd.DataFrame({
    'year_m': [year_m],
    'Mileage': [mileage],
    'seller_type': [seller_type],
    'owner': [owner]
})

if st.button("Calculate Predicted Price", type="primary"):
    try:
        # Get prediction with 95% Confidence (Alpha 0.05)
        # 'obs_ci' gives the prediction interval for an individual observation
        prediction_results = model.get_prediction(input_data)
        summary_frame = prediction_results.summary_frame(alpha=0.05)
        
        predicted_val = summary_frame['mean'][0]
        lower_ci = summary_frame['obs_ci_lower'][0]
        upper_ci = summary_frame['obs_ci_upper'][0]

        # --- Display Results ---
        st.subheader("Results")
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.metric("Estimated Price", f"₹{predicted_val:,.2f}")
        
        with col2:
            # Ensuring price doesn't show as negative
            st.info(f"**95% Lower Bound**\n₹{max(0, lower_ci):,.2f}")
            
        with col3:
            st.info(f"**95% Upper Bound**\n₹{upper_ci:,.2f}")

        st.divider()
        st.caption("Note: The prediction interval represents the range in which a single car's price is expected to fall with 95% confidence.")

    except Exception as e:
        st.warning(f"Prediction Error: {e}")
        st.info("This often happens if the selected category wasn't in the training data.")