from __future__ import annotations

from io import StringIO
from datetime import datetime

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.figure_factory as ff
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    IsolationForest,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    f1_score, mean_absolute_error, mean_squared_error, r2_score,
    precision_score, recall_score,
)
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.utils.multiclass import type_of_target

st.set_page_config(
    page_title="DataPulse AI | Data Science Workbench",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
    .block-container {padding-top: 2rem; padding-bottom: 3rem; max-width: 1500px;}
    [data-testid="stMetric"] {background: var(--secondary-background-color); padding: 16px; border-radius: 12px; border: 1px solid rgba(128,128,128,.18);}
    .hero {padding: 1.4rem 1.6rem; border-radius: 16px; background: linear-gradient(115deg,#10243a,#173e55); color: white; margin-bottom: 1.2rem;}
    .hero h1 {font-size: 2.25rem; margin: 0 0 .35rem 0;}
    .hero p {color: #d2e3ee; margin: 0; font-size: 1rem;}
    .section-note {color: #718096; font-size: .9rem;}
    div[data-testid="stTabs"] button {font-weight: 600;}
</style>
""", unsafe_allow_html=True)


def sample_data() -> pd.DataFrame:
    rng = np.random.default_rng(42)
    n = 650
    age = rng.integers(19, 66, n)
    tenure = rng.integers(1, 73, n)
    monthly = np.clip(rng.normal(72, 19, n), 15, 150).round(2)
    support = rng.poisson(1.4, n)
    plan = rng.choice(["Basic", "Plus", "Premium"], n, p=[.42, .38, .20])
    region = rng.choice(["West", "South", "North", "East"], n)
    logit = -2.1 + .035 * (monthly - 65) + .55 * (support >= 3) - .018 * tenure + .45 * (plan == "Basic")
    probability = 1 / (1 + np.exp(-logit))
    churn = np.where(rng.random(n) < probability, "Yes", "No")
    frame = pd.DataFrame({
        "customer_age": age, "tenure_months": tenure, "monthly_spend": monthly,
        "support_tickets": support, "plan": plan, "region": region, "churn": churn,
    })
    frame.loc[rng.choice(n, 22, replace=False), "monthly_spend"] = np.nan
    frame.loc[rng.choice(n, 12, replace=False), "region"] = None
    return frame


def load_data(uploaded) -> pd.DataFrame:
    if uploaded is None:
        return sample_data()
    try:
        return pd.read_csv(uploaded)
    except Exception as exc:
        st.error(f"Could not read this CSV: {exc}")
        st.stop()


def bytes_csv(frame: pd.DataFrame) -> bytes:
    return frame.to_csv(index=False).encode("utf-8")


def profile_data(frame: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({
        "Column": frame.columns,
        "Data type": [str(frame[c].dtype) for c in frame.columns],
        "Missing": [int(frame[c].isna().sum()) for c in frame.columns],
        "Missing %": [(frame[c].isna().mean() * 100).round(2) for c in frame.columns],
        "Unique": [int(frame[c].nunique(dropna=True)) for c in frame.columns],
    })


def build_preprocessor(X: pd.DataFrame):
    numeric = X.select_dtypes(include=np.number).columns.tolist()
    categorical = X.select_dtypes(exclude=np.number).columns.tolist()
    # Avoid exploding the feature space on identifier-like/high-cardinality columns.
    categorical = [c for c in categorical if X[c].nunique(dropna=True) <= 50]
    dropped = [c for c in X.columns if c not in numeric + categorical]
    transformers = []
    if numeric:
        transformers.append(("numeric", Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]), numeric))
    if categorical:
        transformers.append(("categorical", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]), categorical))
    if not transformers:
        raise ValueError("No usable numeric or categorical features remain.")
    return ColumnTransformer(transformers, remainder="drop"), dropped


def markdown_report(frame: pd.DataFrame) -> str:
    missing = int(frame.isna().sum().sum())
    duplicate = int(frame.duplicated().sum())
    lines = [
        "# DataPulse AI — Dataset report", "",
        f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}", "",
        "## Dataset overview", "",
        f"- Rows: {len(frame):,}",
        f"- Columns: {frame.shape[1]:,}",
        f"- Missing cells: {missing:,}",
        f"- Duplicate rows: {duplicate:,}", "",
        "## Column profile", "",
        profile_data(frame).to_markdown(index=False), "",
        "## Numeric summary", "",
    ]
    numeric = frame.select_dtypes(include=np.number)
    if not numeric.empty:
        lines.append(numeric.describe().round(3).to_markdown())
    else:
        lines.append("No numeric columns were found.")
    lines += ["", "---", "Generated with DataPulse AI."]
    return "\n".join(lines)


st.markdown("""
<div class="hero">
  <h1>📊 DataPulse AI</h1>
  <p>Your end-to-end data science workbench — profile, explore, prepare, model and detect anomalies.</p>
</div>
""", unsafe_allow_html=True)

with st.sidebar:
    st.markdown("## Workspace")
    uploaded = st.file_uploader("Upload a dataset", type=["csv"], help="CSV files only. Data stays in this app session.")
    use_sample = st.toggle("Use built-in sample data", value=uploaded is None)
    st.caption("Tip: start with the sample customer dataset to explore every feature.")
    st.divider()
    st.markdown("### About")
    st.caption("DataPulse AI • Python · Pandas · Scikit-learn · Plotly")
    st.caption("Local-first analytics. No API key required.")

if uploaded is not None and not use_sample:
    df = load_data(uploaded)
else:
    df = sample_data()

if df.empty:
    st.warning("The dataset has no rows. Upload a non-empty CSV to continue.")
    st.stop()

if len(df.columns) < 1:
    st.error("No columns were found.")
    st.stop()

st.caption(f"Currently analyzing **{len(df):,} rows × {len(df.columns):,} columns** · {'Built-in sample' if uploaded is None or use_sample else uploaded.name}")

tabs = st.tabs(["Overview", "Explore", "Prepare data", "Machine learning", "Anomaly detection", "Report"])

# OVERVIEW
with tabs[0]:
    st.subheader("Dataset health")
    missing_cells = int(df.isna().sum().sum())
    duplicate_rows = int(df.duplicated().sum())
    completeness = 100 * (1 - missing_cells / max(df.size, 1))
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Rows", f"{len(df):,}")
    c2.metric("Columns", f"{df.shape[1]:,}")
    c3.metric("Completeness", f"{completeness:.1f}%")
    c4.metric("Duplicate rows", f"{duplicate_rows:,}")
    left, right = st.columns([1.25, 1])
    with left:
        st.markdown("#### Data preview")
        st.dataframe(df.head(12), use_container_width=True, hide_index=True)
    with right:
        st.markdown("#### Missing values by column")
        miss = df.isna().sum().rename("Missing").reset_index(names="Column")
        miss = miss[miss["Missing"] > 0]
        if miss.empty:
            st.success("No missing values detected.")
        else:
            fig = px.bar(miss, x="Missing", y="Column", orientation="h", color="Missing",
                         color_continuous_scale="Blues", template="plotly_white")
            fig.update_layout(height=320, coloraxis_showscale=False, margin=dict(l=10,r=10,t=10,b=10))
            st.plotly_chart(fig, use_container_width=True)
    st.markdown("#### Column profile")
    st.dataframe(profile_data(df), use_container_width=True, hide_index=True)

# EXPLORE
with tabs[1]:
    st.subheader("Explore your data")
    numeric_cols = df.select_dtypes(include=np.number).columns.tolist()
    categorical_cols = df.select_dtypes(exclude=np.number).columns.tolist()
    if numeric_cols:
        chosen_num = st.selectbox("Numeric column", numeric_cols, key="explore_numeric")
        a, b = st.columns(2)
        with a:
            fig = px.histogram(df, x=chosen_num, marginal="box", title=f"Distribution of {chosen_num}", template="plotly_white")
            st.plotly_chart(fig, use_container_width=True)
        with b:
            fig = px.box(df, y=chosen_num, points="outliers", title=f"Spread of {chosen_num}", template="plotly_white")
            st.plotly_chart(fig, use_container_width=True)
        st.markdown("#### Correlation matrix")
        if len(numeric_cols) >= 2:
            corr = df[numeric_cols].corr(numeric_only=True)
            fig = px.imshow(corr, text_auto=".2f", aspect="auto", color_continuous_scale="RdBu_r",
                            zmin=-1, zmax=1, title="Pearson correlation")
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("Add another numeric column to calculate correlations.")
    else:
        st.info("No numeric columns are available for distribution analysis.")
    if categorical_cols:
        st.markdown("#### Category breakdown")
        cat = st.selectbox("Categorical column", categorical_cols, key="explore_category")
        counts = df[cat].fillna("Missing").astype(str).value_counts().head(15).rename_axis("Category").reset_index(name="Count")
        fig = px.bar(counts, x="Category", y="Count", color="Count", template="plotly_white")
        st.plotly_chart(fig, use_container_width=True)
    if len(numeric_cols) >= 2:
        st.markdown("#### Feature relationship")
        xcol, ycol = st.columns(2)
        x = xcol.selectbox("X axis", numeric_cols, index=0, key="scatter_x")
        y = ycol.selectbox("Y axis", numeric_cols, index=min(1, len(numeric_cols)-1), key="scatter_y")
        color_col = st.selectbox("Color by (optional)", ["None"] + categorical_cols, key="scatter_color")
        fig = px.scatter(df, x=x, y=y, color=None if color_col == "None" else color_col,
                         opacity=.72, template="plotly_white")
        st.plotly_chart(fig, use_container_width=True)

# PREPARE
with tabs[2]:
    st.subheader("Prepare data")
    st.write("Create a cleaned copy without changing the original uploaded dataset.")
    clean = df.copy()
    col1, col2 = st.columns(2)
    with col1:
        if st.checkbox("Remove duplicate rows", value=True):
            clean = clean.drop_duplicates()
    with col2:
        missing_strategy = st.selectbox("Missing-value strategy", ["Keep missing values", "Drop rows with missing values", "Fill numeric with median / text with mode"])
    if missing_strategy == "Drop rows with missing values":
        clean = clean.dropna()
    elif missing_strategy.startswith("Fill"):
        for col in clean.columns:
            if clean[col].isna().any():
                if pd.api.types.is_numeric_dtype(clean[col]):
                    clean[col] = clean[col].fillna(clean[col].median())
                else:
                    mode = clean[col].mode(dropna=True)
                    clean[col] = clean[col].fillna(mode.iloc[0] if not mode.empty else "Unknown")
    st.metric("Rows after preparation", f"{len(clean):,}", delta=f"{len(clean)-len(df):+,} rows")
    st.dataframe(clean.head(15), use_container_width=True, hide_index=True)
    st.download_button("⬇ Download cleaned CSV", bytes_csv(clean), "datapulse_cleaned.csv", "text/csv", use_container_width=True)

# MACHINE LEARNING
with tabs[3]:
    st.subheader("Train a baseline model")
    st.caption("Select a target column. The app builds preprocessing and model steps into one reproducible pipeline.")
    target = st.selectbox("Target column", df.columns.tolist(), index=len(df.columns)-1, key="ml_target")
    task = st.radio("Problem type", ["Classification", "Regression"], horizontal=True)
    candidate_features = [c for c in df.columns if c != target]
    selected_features = st.multiselect("Input features", candidate_features, default=candidate_features)
    model_name = st.selectbox(
        "Algorithm",
        ["Random Forest", "Gradient Boosting", "Logistic Regression"] if task == "Classification"
        else ["Random Forest", "Gradient Boosting", "Linear Regression"]
    )
    test_size = st.slider("Test set size", .15, .40, .20, .05)
    train_button = st.button("Train and evaluate", type="primary", use_container_width=True)
    if train_button:
        if not selected_features:
            st.error("Choose at least one input feature.")
        else:
            work = df[selected_features + [target]].dropna(subset=[target]).copy()
            y = work[target]
            X = work[selected_features]
            if task == "Classification" and y.nunique() < 2:
                st.error("Classification requires at least two target classes.")
            elif len(work) < 20:
                st.error("At least 20 labeled rows are recommended for a train/test evaluation.")
            elif task == "Classification" and y.nunique() > 30:
                st.error("The selected target has more than 30 classes. Check whether it is an identifier.")
            else:
                try:
                    preprocessor, dropped = build_preprocessor(X)
                    if dropped:
                        st.warning("Excluded high-cardinality feature(s): " + ", ".join(dropped))
                    if task == "Classification":
                        estimator = {
                            "Random Forest": RandomForestClassifier(n_estimators=250, random_state=42, class_weight="balanced"),
                            "Gradient Boosting": GradientBoostingClassifier(random_state=42),
                            "Logistic Regression": LogisticRegression(max_iter=1500, class_weight="balanced"),
                        }[model_name]
                    else:
                        estimator = {
                            "Random Forest": RandomForestRegressor(n_estimators=250, random_state=42),
                            "Gradient Boosting": GradientBoostingRegressor(random_state=42),
                            "Linear Regression": LinearRegression(),
                        }[model_name]
                    pipeline = Pipeline([("preprocess", preprocessor), ("model", estimator)])
                    stratify = y if task == "Classification" and y.value_counts().min() >= 2 else None
                    X_train, X_test, y_train, y_test = train_test_split(
                        X, y, test_size=test_size, random_state=42, stratify=stratify
                    )
                    pipeline.fit(X_train, y_train)
                    predictions = pipeline.predict(X_test)
                    st.markdown("#### Evaluation results")
                    if task == "Classification":
                        m1, m2, m3 = st.columns(3)
                        m1.metric("Accuracy", f"{accuracy_score(y_test, predictions):.3f}")
                        m2.metric("Precision (weighted)", f"{precision_score(y_test, predictions, average='weighted', zero_division=0):.3f}")
                        m3.metric("F1 (weighted)", f"{f1_score(y_test, predictions, average='weighted', zero_division=0):.3f}")
                        labels = sorted(pd.Series(y_test).unique().tolist(), key=str)
                        cm = confusion_matrix(y_test, predictions, labels=labels)
                        fig = px.imshow(cm, x=[str(v) for v in labels], y=[str(v) for v in labels],
                                        text_auto=True, color_continuous_scale="Blues",
                                        labels=dict(x="Predicted", y="Actual", color="Count"),
                                        title="Confusion matrix")
                        st.plotly_chart(fig, use_container_width=True)
                        st.code(classification_report(y_test, predictions, zero_division=0))
                    else:
                        rmse = mean_squared_error(y_test, predictions) ** .5
                        m1, m2, m3 = st.columns(3)
                        m1.metric("R²", f"{r2_score(y_test, predictions):.3f}")
                        m2.metric("MAE", f"{mean_absolute_error(y_test, predictions):.3f}")
                        m3.metric("RMSE", f"{rmse:.3f}")
                        compare = pd.DataFrame({"Actual": y_test, "Predicted": predictions})
                        fig = px.scatter(compare, x="Actual", y="Predicted", title="Actual vs predicted", template="plotly_white")
                        low = min(compare.min())
                        high = max(compare.max())
                        fig.add_shape(type="line", x0=low, y0=low, x1=high, y1=high, line=dict(dash="dash"))
                        st.plotly_chart(fig, use_container_width=True)
                    st.success(f"{model_name} trained successfully on {len(X_train):,} rows and evaluated on {len(X_test):,} rows.")
                    result = X_test.copy()
                    result["Actual"] = y_test
                    result["Predicted"] = predictions
                    st.download_button("⬇ Download test predictions", bytes_csv(result), "datapulse_predictions.csv", "text/csv")
                except Exception as exc:
                    st.error(f"Training could not be completed: {exc}")
                    st.info("Try a different target, remove identifier columns, or increase the number of labeled rows.")

# ANOMALY DETECTION
with tabs[4]:
    st.subheader("Find unusual observations")
    numeric = df.select_dtypes(include=np.number).columns.tolist()
    if len(numeric) < 1:
        st.info("Anomaly detection requires at least one numeric column.")
    else:
        features = st.multiselect("Numeric features", numeric, default=numeric)
        contamination = st.slider("Expected anomaly fraction", .01, .20, .05, .01)
        if st.button("Run anomaly detection", type="primary"):
            if not features:
                st.error("Select at least one numeric feature.")
            else:
                data = df[features].replace([np.inf, -np.inf], np.nan)
                imputer = SimpleImputer(strategy="median")
                matrix = imputer.fit_transform(data)
                detector = IsolationForest(contamination=contamination, random_state=42)
                labels = detector.fit_predict(matrix)
                output = df.copy()
                output["Anomaly status"] = np.where(labels == -1, "Anomaly", "Normal")
                anomaly_count = int((labels == -1).sum())
                a, b = st.columns(2)
                a.metric("Flagged observations", f"{anomaly_count:,}")
                b.metric("Share flagged", f"{100*anomaly_count/len(df):.1f}%")
                st.dataframe(output[output["Anomaly status"] == "Anomaly"].head(100), use_container_width=True)
                st.download_button("⬇ Download results with anomaly labels", bytes_csv(output), "datapulse_anomalies.csv", "text/csv")

# REPORT
with tabs[5]:
    st.subheader("Export your analysis")
    st.write("Create a portable Markdown snapshot of the current dataset profile.")
    report = markdown_report(df)
    st.download_button("⬇ Download Markdown report", report, "datapulse_report.md", "text/markdown", use_container_width=True)
    with st.expander("Preview report"):
        st.markdown(report)
