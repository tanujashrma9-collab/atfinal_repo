

import pandas as pd
import streamlit as st

from sqlalchemy import create_engine, URL
import pickle
import joblib
import os


# --------------------------------
# 1. LOAD SAVED MODELS
# --------------------------------

BASE_PATH = r"C:\Users\91964"

impute = joblib.load(os.path.join(BASE_PATH, "meanimpute"))

winsor = joblib.load(os.path.join(BASE_PATH, "winzor"))

with open(os.path.join(BASE_PATH, "poly_model.pkl"), "rb") as f:
    poly_model = pickle.load(f)


# --------------------------------
# 2. PREDICTION FUNCTION
# --------------------------------

def predict_AT(data, user, pw, db):

    # Check input data
    if data.empty:
        raise ValueError("Uploaded file is empty.")

    if 'Waist' not in data.columns:
        raise ValueError("Input file must contain the Waist column.")

    # Keep the required feature
    data = data[['Waist']].copy()

    # Convert Waist into numeric format
    data['Waist'] = pd.to_numeric(data['Waist'], errors='coerce')

    # Imputation
    clean1 = pd.DataFrame(
        impute.transform(data),
        columns=['Waist'],
        index=data.index
    )

    # Winsorization
    clean2 = pd.DataFrame(
        winsor.transform(clean1),
        columns=clean1.columns,
        index=clean1.index
    )

    # Prediction
    prediction = pd.DataFrame(
        poly_model.predict(clean2),
        columns=['Pred_AT']
    )

    # Combine prediction with original data
    final = pd.concat(
        [prediction, data.reset_index(drop=True)],
        axis=1
    )

    # Database connection
    connection_url = URL.create(
        drivername="mysql+pymysql",
        username=user,
        password=pw,
        host="localhost",
        port=3306,
        database=db
    )

    engine = create_engine(connection_url)

    try:
        final.to_sql(
            'mpg_predictions',
            con=engine,
            if_exists='replace',
            chunksize=1000,
            index=False
        )
    finally:
        engine.dispose()

    return final


# --------------------------------
# 3. STREAMLIT APPLICATION
# --------------------------------

def main():

    st.title("AT Prediction")
    st.sidebar.title("Fuel Efficiency Prediction")

    st.markdown("""
    <div style="background-color:tomato;padding:10px">
    <h2 style="color:white;text-align:center;">
    AT Prediction ML App
    </h2>
    </div>
    """, unsafe_allow_html=True)

    # File uploader
    uploadedFile = st.sidebar.file_uploader(
        "Choose a file",
        type=['csv', 'xlsx']
    )

    if uploadedFile is None:
        st.warning("Please upload a CSV or Excel file.")
        return

    # Read uploaded file
    try:
        if uploadedFile.name.endswith('.csv'):
            data = pd.read_csv(uploadedFile)
        else:
            data = pd.read_excel(uploadedFile)

        st.subheader("Uploaded Data")
        st.dataframe(data.head())

    except Exception as e:
        st.error(f"File reading error: {e}")
        return

    # Database credentials
    st.sidebar.markdown("### Add Database Credentials")

    user = st.sidebar.text_input("Username")
    pw = st.sidebar.text_input("Password", type="password")
    db = st.sidebar.text_input("Database Name")

    # Prediction button
    if st.button("Predict"):

        if not user or not pw or not db:
            st.error("Please enter all database credentials.")
            return

        try:
            result = predict_AT(data, user, pw, db)

            st.success("Prediction completed successfully!")

            st.subheader("Prediction Results")
            st.dataframe(result)

        except Exception as e:
            st.error(f"Prediction error: {e}")


# --------------------------------
# 4. RUN APPLICATION
# --------------------------------

if __name__ == '__main__':
    main()
