import streamlit as st
import pandas as pd
import joblib
from sklearn.preprocessing import LabelEncoder

st.set_page_config(page_title="Bank Marketing Batch Predictor", layout="wide")
st.title("🏦 Bank Marketing: Batch Prediction System")
st.markdown("Upload a CSV file of customer data to instantly predict term deposit subscriptions.")

# Load the model you just trained
@st.cache_resource
def load_model():
    return joblib.load('model.pkl')

model = load_model()

# File Uploader
uploaded_file = st.file_uploader("Upload Customer Data (CSV)", type=["csv"])

if uploaded_file is not None:
    # Read the uploaded CSV
    df = pd.read_csv(uploaded_file)
    st.write("### 🔍 Data Preview")
    st.dataframe(df.head())
    
    if st.button("🚀 Run Batch Processing"):
        with st.spinner("Processing data and generating predictions..."):
            # Preprocess the data exactly like we did in training
            process_df = df.copy()
            
            # Remove target column if it exists in the upload
            if 'y' in process_df.columns:
                process_df = process_df.drop('y', axis=1)
                
            # Encode categorical variables
            le = LabelEncoder()
            categorical_cols = process_df.select_dtypes(include=['object']).columns
            for col in categorical_cols:
                process_df[col] = le.fit_transform(process_df[col].astype(str))
                
            # Run inference
            predictions = model.predict(process_df)
            
            # Append predictions to the original dataframe for the user
            df['Prediction (0=No, 1=Yes)'] = predictions
            
            st.success("Batch Prediction Complete!")
            st.write("### 📊 Prediction Results")
            st.dataframe(df[['age', 'job', 'marital', 'Prediction (0=No, 1=Yes)']].head(15))
            
            # Create a download button for the results
            csv = df.to_csv(index=False).encode('utf-8')
            st.download_button(
                label="📥 Download Full Predictions CSV",
                data=csv,
                file_name="batch_predictions_results.csv",
                mime="text/csv",
            )