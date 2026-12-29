
import pickle
from pathlib import Path

import pandas as pd
import streamlit as st
import joblib

from sqlalchemy import create_engine, URL


# File paths
BASE_PATH = Path(__file__).parent


# Load saved models
    impute = patch_imputers(joblib.load(impute_path))
    winsor = patch_imputers(joblib.load(winsor_path))

    with open(model_path, "rb") as f:
        poly_model = patch_imputers(pickle.load(f))
@st.cache_resource
def load_models():

   from sklearn.impute import SimpleImputer


def patch_imputers(obj, seen=None):
    """Add the attribute missing from imputers saved by older scikit-learn."""
    seen = set() if seen is None else seen
    if id(obj) in seen:
        return obj
    seen.add(id(obj))

    if isinstance(obj, SimpleImputer):
        if not hasattr(obj, "_fill_dtype") and hasattr(obj, "statistics_"):
            obj._fill_dtype = getattr(obj, "_fit_dtype", obj.statistics_.dtype)
    elif isinstance(obj, (list, tuple)):
        for item in obj:
            patch_imputers(item, seen)
    elif isinstance(obj, dict):
        for item in obj.values():
            patch_imputers(item, seen)
    elif hasattr(obj, "__dict__"):
        patch_imputers(vars(obj), seen)
    return obj

# Database connection
@st.cache_resource
def get_engine():
    connection_url = URL.create(
        drivername="mysql+pymysql",
        username=st.secrets["mysql"]["user"],
        password=st.secrets["mysql"]["password"],
        host=st.secrets["mysql"]["host"],
        port=int(st.secrets["mysql"].get("port", 3306)),
        database=st.secrets["mysql"]["database"]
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
        index=data.index
    )

    # Winsorization
    clean2 = pd.DataFrame(
        winsor.transform(clean1),
        columns=clean1.columns,
        index=data.index
    )

    # Prediction
    prediction = pd.DataFrame(
        poly_model.predict(clean2),
        columns=["Pred_AT"],
        index=data.index
    )

    final = pd.concat([prediction, data], axis=1)

    # Store result in MySQL
    engine = get_engine()

    final.to_sql(
        name="mpg_predictions",
        con=engine,
        if_exists="replace",
        chunksize=1000,
        index=False
    )

    return final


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
        unsafe_allow_html=True
    )

    uploadedFile = st.sidebar.file_uploader(
        "Choose a file",
        type=["csv", "xlsx"]
    )

    if uploadedFile is None:
        st.warning("Please upload a CSV or Excel file.")
        return

    try:
        if uploadedFile.name.endswith(".csv"):
            data = pd.read_csv(uploadedFile)
        else:
            data = pd.read_excel(uploadedFile)

        if data.empty:
            st.error("The uploaded file is empty.")
            return

        st.subheader("Uploaded Data")
        st.dataframe(data)

    except Exception as e:
        st.error(f"File reading error: {e}")
        return

    if st.button("Predict"):
        try:
            with st.spinner("Generating predictions..."):
                result = predict_AT(data)

            st.success("Prediction completed successfully!")
            st.subheader("Prediction Results")
            st.dataframe(result)

        except Exception as e:
            st.error(f"Prediction error: {e}")


if __name__ == "__main__":
    main()

