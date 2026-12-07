import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib
from io import BytesIO

from sklearn.model_selection import train_test_split
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor, GradientBoostingRegressor

st.set_page_config(page_title="House Price Predictor", page_icon="🏠", layout="wide")

st.title("🏠 House Price Prediction System")
st.caption("Ames Housing dataset • Regression • Model comparison • Interactive prediction")

st.warning(
    "Dataset note: This project uses the Ames, Iowa housing dataset. "
    "Predictions are estimates for data similar to this dataset, not verified current market prices "
    "for India or other locations."
)

@st.cache_data
def load_csv(file):
    return pd.read_csv(file)

def make_pipeline(model):
    return Pipeline([
        ("preprocessor", ColumnTransformer(
            transformers=[
                ("numeric", Pipeline([
                    ("imputer", SimpleImputer(strategy="median"))
                ]), numeric_cols),
                ("categorical", Pipeline([
                    ("imputer", SimpleImputer(strategy="most_frequent")),
                    ("onehot", OneHotEncoder(handle_unknown="ignore"))
                ]), categorical_cols)
            ],
            remainder="drop",
            sparse_threshold=0.0
        )),
        ("model", clone(model))
    ])

with st.sidebar:
    st.header("Model configuration")
    validation_percent = st.slider("Validation split (%)", 10, 35, 20, 5)
    seed = st.number_input("Random seed", min_value=0, max_value=9999, value=42)
    st.caption("The app compares Ridge, Random Forest, Extra Trees and Gradient Boosting.")

train_file = st.file_uploader("Upload training file: train.csv", type="csv", key="train_csv")

if train_file is not None:
    try:
        df = load_csv(train_file)
        if "SalePrice" not in df.columns:
            st.error("train.csv must contain the SalePrice column.")
            st.stop()

        st.success(f"Training data loaded: {df.shape[0]} rows × {df.shape[1]} columns")
        with st.expander("View dataset preview"):
            st.dataframe(df.head(10), use_container_width=True)

        if st.button("Train and compare models", type="primary", use_container_width=True):
            with st.spinner("Training and evaluating four regression algorithms..."):
                y = pd.to_numeric(df["SalePrice"], errors="coerce")
                X = df.drop(columns=["SalePrice", "Id"], errors="ignore").copy()
                valid = y.notna() & (y > 0)
                X = X.loc[valid].copy()
                y = y.loc[valid].copy()

                numeric_cols = X.select_dtypes(include=["number"]).columns.tolist()
                categorical_cols = [c for c in X.columns if c not in numeric_cols]

                X_train, X_valid, y_train, y_valid = train_test_split(
                    X, y, test_size=validation_percent / 100, random_state=int(seed)
                )

                candidates = {
                    "Ridge Regression": Ridge(alpha=10.0),
                    "Random Forest": RandomForestRegressor(
                        n_estimators=300, min_samples_leaf=1,
                        random_state=int(seed), n_jobs=-1
                    ),
                    "Extra Trees": ExtraTreesRegressor(
                        n_estimators=300, min_samples_leaf=1,
                        random_state=int(seed), n_jobs=-1
                    ),
                    "Gradient Boosting": GradientBoostingRegressor(
                        n_estimators=150, learning_rate=0.05,
                        max_depth=2, random_state=int(seed)
                    )
                }

                rows = []
                fitted = {}
                for name, estimator in candidates.items():
                    pipe = make_pipeline(estimator)
                    pipe.fit(X_train, y_train)
                    p = pipe.predict(X_valid)
                    rows.append({
                        "Model": name,
                        "R2": r2_score(y_valid, p),
                        "MAE": mean_absolute_error(y_valid, p),
                        "RMSE": np.sqrt(mean_squared_error(y_valid, p))
                    })
                    fitted[name] = pipe

                results = pd.DataFrame(rows).sort_values("R2", ascending=False).reset_index(drop=True)
                best_name = results.iloc[0]["Model"]

                # Refit the best algorithm on all labelled rows for final use.
                final_model = make_pipeline(candidates[best_name])
                final_model.fit(X, y)

                # Baseline row lets the manual predictor fill unasked-for columns sensibly.
                baseline = {}
                for col in numeric_cols:
                    baseline[col] = float(X[col].median()) if X[col].notna().any() else 0.0
                for col in categorical_cols:
                    modes = X[col].mode(dropna=True)
                    baseline[col] = modes.iloc[0] if len(modes) else "Unknown"

                state = {
                    "model": final_model,
                    "best_name": best_name,
                    "results": results,
                    "columns": X.columns.tolist(),
                    "numeric_cols": numeric_cols,
                    "categorical_cols": categorical_cols,
                    "baseline": baseline,
                    "neighborhoods": sorted(X["Neighborhood"].dropna().astype(str).unique().tolist())
                        if "Neighborhood" in X.columns else []
                }
                validation_data = {
                    "actual": y_valid.reset_index(drop=True),
                    "predicted": fitted[best_name].predict(X_valid)
                }
                # Keep validation data with the model as well as in session state.
                state["validation"] = validation_data
                st.session_state["trained_house_model"] = state
                st.session_state["house_validation"] = validation_data
                st.success(f"Training complete. Best validation model: {best_name}")

    except Exception as e:
        st.error(f"Could not train the model: {e}")

state = st.session_state.get("trained_house_model")

if state:
    st.divider()
    st.header("1. Model comparison")
    st.dataframe(
        state["results"].style.format({"R2": "{:.4f}", "MAE": "${:,.0f}", "RMSE": "${:,.0f}"}),
        use_container_width=True,
        hide_index=True
    )
    best = state["results"].iloc[0]
    a, b, c = st.columns(3)
    a.metric("Best model", state["best_name"])
    b.metric("Validation R²", f"{best['R2']:.4f}")
    c.metric("Validation MAE", f"${best['MAE']:,.0f}")
    st.caption("R² is a validation score, not a guarantee of accuracy on every future house.")

    # Use the validation data stored with the trained model first. The fallback
    # also supports a session created by an earlier version of this app.
    vals = state.get("validation", st.session_state.get("house_validation"))
    if vals is not None:
        fig, ax = plt.subplots()
        ax.scatter(vals["actual"], vals["predicted"], alpha=0.6)
        lo = min(float(vals["actual"].min()), float(np.min(vals["predicted"])))
        hi = max(float(vals["actual"].max()), float(np.max(vals["predicted"])))
        ax.plot([lo, hi], [lo, hi], linestyle="--")
        ax.set_xlabel("Actual SalePrice")
        ax.set_ylabel("Predicted SalePrice")
        ax.set_title("Actual vs Predicted (validation set)")
        st.pyplot(fig)
        plt.close(fig)
    else:
        st.info("Validation plot is unavailable in this saved session. Click 'Train and compare models' again to regenerate it.")

    st.divider()
    st.header("2. Predict an individual house")
    st.write("Enter the main house details. Other dataset features are filled using training-set median/mode values.")
    with st.form("house_prediction_form"):
        col1, col2, col3 = st.columns(3)
        with col1:
            overall_qual = st.slider("Overall quality (1–10)", 1, 10, 6)
            living_area = st.number_input("Above-ground living area (sq ft)", 300, 6000, 1500, 50)
            lot_area = st.number_input("Lot area (sq ft)", 500, 100000, 9000, 250)
        with col2:
            year_built = st.number_input("Year built", 1870, 2026, 2000)
            garage_cars = st.selectbox("Garage capacity (cars)", [0, 1, 2, 3, 4])
            total_basement = st.number_input("Total basement area (sq ft)", 0, 5000, 800, 50)
        with col3:
            bedrooms = st.selectbox("Bedrooms above ground", [1, 2, 3, 4, 5, 6, 7, 8])
            full_bath = st.selectbox("Full bathrooms", [0, 1, 2, 3, 4])
            neighborhood_options = state["neighborhoods"]
            neighborhood = st.selectbox(
                "Neighborhood",
                neighborhood_options if neighborhood_options else ["Unknown"]
            )

        submitted = st.form_submit_button("Estimate house price", type="primary", use_container_width=True)

    if submitted:
        row = state["baseline"].copy()
        user_values = {
            "OverallQual": overall_qual,
            "GrLivArea": living_area,
            "LotArea": lot_area,
            "YearBuilt": year_built,
            "GarageCars": garage_cars,
            "TotalBsmtSF": total_basement,
            "BedroomAbvGr": bedrooms,
            "FullBath": full_bath,
            "Neighborhood": neighborhood
        }
        for key, value in user_values.items():
            if key in row:
                row[key] = value
        input_df = pd.DataFrame([row], columns=state["columns"])
        estimate = float(state["model"].predict(input_df)[0])
        st.success(f"Estimated sale price: ${estimate:,.0f}")
        st.caption("This is a model estimate, not a professional appraisal or a guaranteed sale price.")

    st.divider()
    st.header("3. Predict the Kaggle test dataset")
    test_file = st.file_uploader("Upload test.csv (without SalePrice)", type="csv", key="test_csv")
    if test_file is not None:
        try:
            test_df = load_csv(test_file)
            ids = test_df["Id"].copy() if "Id" in test_df.columns else pd.Series(
                range(1, len(test_df) + 1), name="Id"
            )
            test_X = test_df.drop(columns=["Id"], errors="ignore")
            test_X = test_X.reindex(columns=state["columns"])
            predictions = state["model"].predict(test_X)
            submission = pd.DataFrame({"Id": ids, "SalePrice": predictions})
            st.success(f"Generated {len(submission):,} predictions.")
            st.dataframe(submission.head(10), use_container_width=True)
            st.download_button(
                "Download house_price_predictions.csv",
                data=submission.to_csv(index=False).encode("utf-8"),
                file_name="house_price_predictions.csv",
                mime="text/csv"
            )
        except Exception as e:
            st.error(f"Could not predict test.csv: {e}")

    model_data = BytesIO()
    joblib.dump(state, model_data)
    st.download_button(
        "Download trained model (.pkl)",
        data=model_data.getvalue(),
        file_name="house_price_model.pkl",
        mime="application/octet-stream"
    )
else:
    st.info("Upload train.csv, then click 'Train and compare models' to get started.")
