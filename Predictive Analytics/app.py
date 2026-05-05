import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score

st.set_page_config(page_title="Predictive Analytics Dashboard", layout="wide")

st.title("📊 Predictive Analytics Using Historical Data")
st.write("Forecast future sales trends using Machine Learning")

# Upload dataset
uploaded_file = st.file_uploader("Upload Dataset (CSV)", type=["csv"])

if uploaded_file:
    df = pd.read_csv(uploaded_file)

    # Preprocess
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date")

    df["day"] = (df["date"] - df["date"].min()).dt.days

    X = df[["day", "ad_spend"]]
    y = df["sales"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, shuffle=False
    )

    model = LinearRegression()
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    mae = mean_absolute_error(y_test, predictions)
    r2 = r2_score(y_test, predictions)

    st.subheader("📌 Model Performance")
    st.write("MAE:", round(mae, 2))
    st.write("R² Score:", round(r2, 2))

    # Plot results
    fig, ax = plt.subplots()
    ax.plot(df["date"].iloc[-len(y_test):], y_test, label="Actual")
    ax.plot(df["date"].iloc[-len(y_test):], predictions, label="Predicted")
    ax.legend()
    ax.set_title("Actual vs Predicted Sales")
    st.pyplot(fig)

    # Future prediction
    st.subheader("🔮 Future Prediction")

    future_days = st.slider("Days to Predict", 1, 100, 30)

    last_day = df["day"].max()
    future_df = pd.DataFrame({
        "day": range(last_day+1, last_day+future_days+1),
        "ad_spend": np.random.randint(20, 100, future_days)
    })

    future_pred = model.predict(future_df)

    fig2, ax2 = plt.subplots()
    ax2.plot(range(future_days), future_pred)
    ax2.set_title("Future Sales Forecast")
    st.pyplot(fig2)

else:
    st.info("Upload the dataset to start analysis")
