import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# --------------------------------------------------
# Page Config
# --------------------------------------------------
st.set_page_config(page_title="Multiple Linear Regression", layout="centered")

# --------------------------------------------------
# Load CSS
# --------------------------------------------------
def load_css(file):
    try:
        with open(file) as f:
            st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)
    except:
        pass

load_css("style.css")

# --------------------------------------------------
# Title
# --------------------------------------------------
st.markdown("""
<div class="card">
<h1>Multiple Linear Regression</h1>
<p>Predict <b>Medical Insurance Charges</b> using 
<b>Age</b>, <b>BMI</b> and <b>Children</b></p>
</div>
""", unsafe_allow_html=True)

# --------------------------------------------------
# Load Dataset
# --------------------------------------------------
@st.cache_data
def load_data():
    return pd.read_csv("insurance.csv")

df = load_data()

# --------------------------------------------------
# Dataset Preview
# --------------------------------------------------
st.markdown('<div class="card">', unsafe_allow_html=True)
st.subheader("Dataset Preview")
st.dataframe(df.head())
st.markdown('</div>', unsafe_allow_html=True)

# --------------------------------------------------
# Prepare Data (MLR)
# --------------------------------------------------
X = df[["age", "bmi", "children"]]
y = df["charges"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# --------------------------------------------------
# Train Model
# --------------------------------------------------
model = LinearRegression()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

# --------------------------------------------------
# Metrics
# --------------------------------------------------
mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)
adj_r2 = 1 - (1 - r2) * (len(y_test) - 1) / (len(y_test) - X.shape[1] - 1)

# --------------------------------------------------
# Model Performance
# --------------------------------------------------
st.markdown('<div class="card">', unsafe_allow_html=True)
st.subheader("Model Performance")

c1, c2 = st.columns(2)
c1.metric("MAE", f"{mae:.2f}")
c2.metric("RMSE", f"{rmse:.2f}")

c3, c4 = st.columns(2)
c3.metric("R²", f"{r2:.3f}")
c4.metric("Adj R²", f"{adj_r2:.3f}")

st.markdown('</div>', unsafe_allow_html=True)

# --------------------------------------------------
# Model Interpretation
# --------------------------------------------------
st.markdown(f"""
<div class="card">
<h3>Model Interpretation</h3>
<p>
<b>Coefficient (Age):</b> {model.coef_[0]:.2f}<br>
<b>Coefficient (BMI):</b> {model.coef_[1]:.2f}<br>
<b>Coefficient (Children):</b> {model.coef_[2]:.2f}<br><br>
<b>Intercept:</b> {model.intercept_:.2f}
</p>
</div>
""", unsafe_allow_html=True)

# --------------------------------------------------
# Prediction (SLIDERS)
# --------------------------------------------------
st.markdown('<div class="card">', unsafe_allow_html=True)
st.subheader("Predict Insurance Charges")

age = st.slider(
    "Age",
    int(df["age"].min()),
    int(df["age"].max()),
    30
)

bmi = st.slider(
    "BMI",
    float(df["bmi"].min()),
    float(df["bmi"].max()),
    25.0
)

children = st.slider(
    "Number of Children",
    int(df["children"].min()),
    int(df["children"].max()),
    1
)

input_scaled = scaler.transform([[age, bmi, children]])
prediction = model.predict(input_scaled)[0]

st.markdown(
    f'<div class="prediction-box">Predicted Charges: ₹ {prediction:.2f}</div>',
    unsafe_allow_html=True
)

st.markdown('</div>', unsafe_allow_html=True)
