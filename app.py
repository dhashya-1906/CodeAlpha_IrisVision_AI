import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="IrisVision AI",
    page_icon="🌸",
    layout="wide"
)

# --------------------------------------------------
# BOTANICAL MINIMAL THEME
# --------------------------------------------------

st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Playfair+Display:wght@500;600;700&display=swap');

.stApp {
    background-color: #F7F8F1;
    color: #263B2D;
    font-family: 'DM Sans', sans-serif;
}

[data-testid="stSidebar"] {
    background-color: #E8EEDF;
    border-right: 1px solid #D5DDCC;
}

[data-testid="stSidebar"] * {
    color: #263B2D !important;
}

h1, h2, h3 {
    font-family: 'Playfair Display', serif !important;
    color: #294936 !important;
}

p, label, span {
    color: #425747;
}

.hero {
    background: linear-gradient(120deg, #E5EDDF, #F1F3E8);
    padding: 35px;
    border-radius: 22px;
    border: 1px solid #D9E2D2;
    margin-bottom: 25px;
}

.hero h1 {
    font-size: 42px;
    margin-bottom: 8px;
}

.hero p {
    font-size: 16px;
    color: #526B57;
}

.metric-card {
    background-color: #FFFFFF;
    padding: 22px;
    border-radius: 16px;
    border: 1px solid #E0E7DA;
    box-shadow: 0 3px 12px rgba(43, 72, 49, 0.05);
}

.metric-label {
    font-size: 14px;
    color: #71816F;
}

.metric-value {
    font-size: 28px;
    font-weight: 700;
    color: #315B3D;
}

.info-card {
    background-color: #FFFFFF;
    padding: 22px;
    border-radius: 16px;
    border: 1px solid #E0E7DA;
    margin-bottom: 15px;
}

div.stButton > button {
    background-color: #426B4B;
    color: white;
    border: none;
    border-radius: 10px;
    padding: 10px 24px;
    font-weight: 600;
}

div.stButton > button:hover {
    background-color: #31583A;
    color: white;
    border: none;
}

div[data-testid="stNumberInput"] input {
    background-color: white;
    border-radius: 8px;
}

.footer {
    text-align: center;
    color: #82917E;
    padding: 25px;
    font-size: 13px;
}

</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# LOAD DATASET
# --------------------------------------------------

@st.cache_data
def load_data():
    return pd.read_csv("Iris.csv")


try:
    df = load_data()
except Exception:
    st.error("Iris.csv file not found. Please keep it in the same folder as app.py.")
    st.stop()


# Remove unnecessary columns
df = df.loc[:, ~df.columns.astype(str).str.contains("^Unnamed", case=False)]

# Find target column
target_candidates = ["species", "class", "target"]

target_column = next(
    (col for col in df.columns if col.lower() in target_candidates),
    None
)

if target_column is None:
    st.error("Target column not found. Please check your Iris.csv dataset.")
    st.stop()

# Remove ID columns
id_columns = [
    col for col in df.columns
    if col.lower() in ["id", "id."]
]

df = df.drop(columns=id_columns, errors="ignore")

# Select numeric features
feature_columns = [
    col for col in df.select_dtypes(include="number").columns
]

if len(feature_columns) == 0:
    st.error("No numeric feature columns found in the dataset.")
    st.stop()

# Remove rows with missing values
df = df.dropna(subset=feature_columns + [target_column])

X = df[feature_columns]
y = df[target_column]

# --------------------------------------------------
# TRAIN MACHINE LEARNING MODEL
# --------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

model.fit(X_train, y_train)

y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)

# --------------------------------------------------
# SIDEBAR NAVIGATION
# --------------------------------------------------

st.sidebar.markdown("# 🌿 IrisVision AI")
st.sidebar.caption("AI-Powered Flower Classification")

st.sidebar.markdown("---")

page = st.sidebar.radio(
    "NAVIGATION",
    ["Dashboard", "Flower Prediction", "Model Analysis"]
)

st.sidebar.markdown("---")
st.sidebar.markdown("### About Project")
st.sidebar.write(
    "An intelligent machine learning application "
    "that identifies Iris flower species using "
    "flower measurements."
)

st.sidebar.markdown("---")
st.sidebar.caption("Developed using Python & Machine Learning")


# --------------------------------------------------
# DASHBOARD
# --------------------------------------------------

if page == "Dashboard":

    st.markdown("""
    <div class="hero">
        <h1>🌸 Welcome to IrisVision AI</h1>
        <p>
        Discover the world of flowers through Artificial Intelligence.
        Predict Iris flower species using machine learning.
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.subheader("Project Overview")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">Total Records</div>
            <div class="metric-value">{len(df)}</div>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">Flower Species</div>
            <div class="metric-value">{y.nunique()}</div>
        </div>
        """, unsafe_allow_html=True)

    with col3:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">Model Accuracy</div>
            <div class="metric-value">{accuracy * 100:.2f}%</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("---")

    st.subheader("About Iris Classification")

    st.markdown("""
    <div class="info-card">
        <h3>🌱 What does this project do?</h3>
        IrisVision AI uses a Random Forest machine learning
        algorithm to classify Iris flowers into different species.
        <br><br>
        <b>Input:</b> Sepal and petal measurements.<br>
        <b>Output:</b> Predicted Iris flower species.
    </div>
    """, unsafe_allow_html=True)

    st.subheader("Flower Species")

    species = sorted(y.unique())

    cols = st.columns(len(species))

    for i, name in enumerate(species):
        with cols[i]:
            st.markdown(f"""
            <div class="info-card">
                <h3>🌸 {name}</h3>
                <p>Iris flower category</p>
            </div>
            """, unsafe_allow_html=True)


# --------------------------------------------------
# FLOWER PREDICTION
# --------------------------------------------------

elif page == "Flower Prediction":

    st.markdown("""
    <div class="hero">
        <h1>🌼 Flower Prediction</h1>
        <p>Enter flower measurements to identify its species.</p>
    </div>
    """, unsafe_allow_html=True)

    st.subheader("Enter Flower Measurements")

    st.write("Adjust the values below and click Predict Flower.")

    input_values = {}

    col1, col2 = st.columns(2)

    for i, feature in enumerate(feature_columns):

        feature_min = float(X[feature].min())
        feature_max = float(X[feature].max())
        feature_median = float(X[feature].median())

        if feature_min == feature_max:
            feature_max = feature_min + 1.0

        with (col1 if i % 2 == 0 else col2):

            input_values[feature] = st.number_input(
                feature.replace("_", " ").title(),
                min_value=feature_min,
                max_value=feature_max,
                value=feature_median,
                step=0.1,
                format="%.2f"
            )

    st.markdown("---")

    if st.button("🌿 Predict Flower", use_container_width=True):

        input_df = pd.DataFrame(
            [input_values],
            columns=feature_columns
        )

        prediction = model.predict(input_df)[0]
        probabilities = model.predict_proba(input_df)[0]

        st.success(f"Predicted Flower Species: {prediction}")

        st.subheader("Prediction Confidence")

        probability_df = pd.DataFrame({
            "Species": model.classes_,
            "Probability": probabilities
        })

        probability_df["Percentage"] = (
            probability_df["Probability"] * 100
        )

        for _, row in probability_df.iterrows():

            st.write(
                f"🌸 {row['Species']} — {row['Percentage']:.2f}%"
            )

            st.progress(float(row["Probability"]))

        st.balloons()


# --------------------------------------------------
# MODEL ANALYSIS
# --------------------------------------------------

elif page == "Model Analysis":

    st.markdown("""
    <div class="hero">
        <h1>📊 Model Analysis</h1>
        <p>Understand the performance of the Iris classification model.</p>
    </div>
    """, unsafe_allow_html=True)

    st.subheader("Model Performance")

    col1, col2 = st.columns(2)

    with col1:
        st.metric("Accuracy", f"{accuracy * 100:.2f}%")

    with col2:
        st.metric("Algorithm", "Random Forest")

    st.markdown("---")

    # Confusion Matrix
    st.subheader("Confusion Matrix")

    cm = confusion_matrix(
        y_test,
        y_pred,
        labels=model.classes_
    )

    fig, ax = plt.subplots(figsize=(7, 4))

    ax.imshow(cm, cmap="Greens")

    ax.set_xticks(range(len(model.classes_)))
    ax.set_yticks(range(len(model.classes_)))

    ax.set_xticklabels(model.classes_, rotation=20)
    ax.set_yticklabels(model.classes_)

    ax.set_xlabel("Predicted Species")
    ax.set_ylabel("Actual Species")
    ax.set_title("Confusion Matrix")

    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j, i, cm[i, j],
                ha="center",
                va="center",
                color="#263B2D"
            )

    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    st.markdown("---")

    # Feature Importance
    st.subheader("Feature Importance")

    importance = pd.DataFrame({
        "Feature": feature_columns,
        "Importance": model.feature_importances_
    }).sort_values("Importance", ascending=True)

    fig2, ax2 = plt.subplots(figsize=(8, 4))

    ax2.barh(
        importance["Feature"],
        importance["Importance"]
    )

    ax2.set_xlabel("Importance Score")
    ax2.set_title("Important Flower Measurements")

    fig2.tight_layout()
    st.pyplot(fig2)
    plt.close(fig2)

    st.markdown("---")

    st.subheader("Classification Report")

    report = classification_report(
        y_test,
        y_pred,
        output_dict=True,
        zero_division=0
    )

    st.dataframe(
        pd.DataFrame(report).transpose(),
        use_container_width=True
    )


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.markdown("""
<div class="footer">
    🌿 IrisVision AI | AI-Powered Flower Classification
    <br>
    Built with Python, Streamlit and Scikit-learn
</div>
""", unsafe_allow_html=True)