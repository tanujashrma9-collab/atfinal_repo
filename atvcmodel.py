import pickle
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st
from sqlalchemy import create_engine, URL


# File paths
BASE_PATH = Path(__file__).parent


# Load saved models
@st.cache_resource
def load_models():
    import sklearn

    st.write("Scikit-learn version:", sklearn.__version__)

    impute = joblib.load(BASE_PATH / "meanimpute")
    winsor = joblib.load(BASE_PATH / "winzor")

    with open(BASE_PATH / "poly_model.pkl", "rb") as f:
        poly_model = pickle.load(f)

    return impute, winsor, poly_model


# Database connection
@st.cache_resource
def get_engine():
    connection_url = URL.create(
        drivername="mysql+pymysql",
        username=st.secrets["mysql"]["user"],
        password=st.secrets["mysql"]["password"],
        host=st.secrets["mysql"]["host"],
        port=int(st.secrets["mysql"].get("port", 3306)),
        database=st.secrets["mysql"]["database"],
    )
    return create_engine(connection_url)


# Prediction function
def predict_AT(data):
    impute, winsor, poly_model = load_models()

    # Select numeric columns
    numeric_data = data.select_dtypes(include=["number"])

    if numeric_data.empty:
        raise ValueError("Uploaded file has no numeric columns.")

    # Match training feature columns
    if hasattr(impute, "feature_names_in_"):
        features = list(impute.feature_names_in_)
        missing = set(features) - set(numeric_data.columns)

        if missing:
            raise ValueError(f"Missing required columns: {list(missing)}")

        numeric_data = numeric_data[features]

    # Imputation
    clean1 = pd.DataFrame(
        impute.transform(numeric_data),
        columns=numeric_data.columns,
        index=data.index,
    )

    # Winsorization
    clean2 = pd.DataFrame(
        winsor.transform(clean1),
        columns=clean1.columns,
        index=data.index,
    )

    # Prediction
    prediction = pd.DataFrame(
        poly_model.predict(clean2),
        columns=["Pred_AT"],
        index=data.index,
    )

    return pd.concat([prediction, data], axis=1)


# Save results to MySQL
def save_to_database(results):
    results.to_sql(
        name="mpg_predictions",
        con=get_engine(),
        if_exists="replace",  # use "append" to keep earlier results
        chunksize=1000,
        index=False,
    )


# Streamlit application
def main():
    st.title("AT Prediction")
    st.sidebar.title("AT Prediction")

    st.markdown(
        """
        <div style="background-color:tomato;padding:10px">
        <h2 style="color:white;text-align:center;">
        AT Prediction ML App
        </h2>
        </div>
        """,
        unsafe_allow_html=True,
    )

    uploaded_file = st.sidebar.file_uploader(
        "Choose a file",
        type=["csv", "xlsx"],
    )

    if uploaded_file is None:
        st.warning("Please upload a CSV or Excel file.")
        return

    try:
        if uploaded_file.name.lower().endswith(".csv"):
            data = pd.read_csv(uploaded_file)
        else:
            data = pd.read_excel(uploaded_file)
    except Exception as e:
        st.error(f"File reading error: {e}")
        return

    if data.empty:
        st.error("The uploaded file is empty.")
        return

    st.subheader("Uploaded Data")
    st.dataframe(data)

    if st.button("Predict"):
        try:
            with st.spinner("Generating predictions..."):
                result = predict_AT(data)
        except Exception as e:
            st.error(f"Prediction error: {e}")
            return

        st.success("Prediction completed successfully!")
        st.subheader("Prediction Results")
        st.dataframe(result)

        # A database problem should not hide the predictions
        try:
            save_to_database(result)
            st.info("Results saved to the database.")
        except Exception as e:
            st.warning(f"Predictions were not saved to the database: {e}")


if __name__ == "__main__":
    main()
