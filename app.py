import pandas as pd
import numpy as np
import streamlit as st
import warnings
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier

warnings.filterwarnings("ignore")

st.title("📱 Mobile Price Prediction (KNN)")

# ----------------------------
# Train model
# ----------------------------
@st.cache_data
def train_model():
    df = pd.read_csv("Mobile_data.csv")

    df["px_height"] = np.where(df["px_height"] == 0, 125, df["px_height"])
    df["sc_w"] = np.where(df["sc_w"] == 0, 2, df["sc_w"])

    X = df.drop(columns="Price")
    y = df["Price"]

    x_train, x_test, y_train, y_test = train_test_split(
        X, y, stratify=y, test_size=0.2, random_state=88
    )

    knn = KNeighborsClassifier(n_neighbors=5)
    knn.fit(x_train, y_train)

    return knn, X.columns


knn, feature_names = train_model()

# ----------------------------
# User inputs
# ----------------------------
st.subheader("Enter Mobile Specifications")

user_data = {}

binary_cols = ["blue", "dual_sim", "four_g", "three_g", "touch_screen", "wifi"]

for col in feature_names:
    if col in binary_cols:
        user_data[col] = st.selectbox(col, [0, 1])
    else:
        user_data[col] = st.slider(col, 0, 5000, 100)

# ----------------------------
# Prediction
# ----------------------------
if st.button("Predict Price"):
    input_df = pd.DataFrame([user_data])
    prediction = knn.predict(input_df)[0]

    price_map = {
        0: "Low Cost 📉",
        1: "Medium Cost 💰",
        2: "High Cost 💎",
        3: "Very High Cost 👑"
    }

    st.success(f"Predicted Price Range: **{price_map[prediction]}**")
