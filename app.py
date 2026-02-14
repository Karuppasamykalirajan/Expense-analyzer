import streamlit as st
import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
import plotly.express as px

st.set_page_config(page_title="Smart Expense Analyzer", layout="wide")

st.title("💰 Smart Expense Behavior Analyzer")

# ---------------- USER SIDEBAR ----------------
st.sidebar.title("👤 User")
user = st.sidebar.text_input("Enter your name")

if user:
    st.sidebar.success(f"Welcome {user}!")

# ---------------- LOAD DATA ----------------
uploaded_file = st.file_uploader("Upload expense CSV", type=["csv"])

if uploaded_file:
    df = pd.read_csv(uploaded_file)
else:
    try:
        df = pd.read_csv("sample_expenses.csv")
    except:
        df = pd.DataFrame(columns=["date", "category", "amount"])

if not df.empty:
    df["date"] = pd.to_datetime(df["date"])

# ---------------- DASHBOARD METRICS ----------------
st.subheader("📊 Expense Dashboard")

if not df.empty:
    total_spent = df["amount"].sum()
    avg_spent = df["amount"].mean()

    col1, col2 = st.columns(2)

    with col1:
        st.metric("Total Spending", f"₹{total_spent:.2f}")

    with col2:
        st.metric("Average Expense", f"₹{avg_spent:.2f}")
else:
    total_spent = 0

# ---------------- BUDGET TRACKER ----------------
st.subheader("🎯 Budget Tracker")

budget = st.number_input("Set monthly budget", min_value=0)

if budget > 0:
    remaining = budget - total_spent
    st.progress(min(total_spent / budget, 1.0))

    if remaining > 0:
        st.success(f"₹{remaining:.2f} remaining")
    else:
        st.error("⚠ Budget exceeded!")

# ---------------- INTERACTIVE CATEGORY CHART ----------------
if not df.empty:

    st.subheader("📊 Interactive Category Spending")

    category_sum = df.groupby("category")["amount"].sum().reset_index()

    fig = px.pie(
        category_sum,
        names="category",
        values="amount",
        hole=0.4,
        title="Expense Distribution"
    )

    st.plotly_chart(fig, use_container_width=True)

# ---------------- INTERACTIVE MONTHLY TREND ----------------
if not df.empty:

    st.subheader("📈 Interactive Monthly Trend")

    df["month"] = df["date"].dt.to_period("M").astype(str)
    monthly = df.groupby("month")["amount"].sum().reset_index()

    fig = px.line(
        monthly,
        x="month",
        y="amount",
        markers=True,
        title="Monthly Spending Trend"
    )

    st.plotly_chart(fig, use_container_width=True)

# ---------------- SPENDING HEAT CHART ----------------
if not df.empty:

    st.subheader("🔥 Spending Intensity Chart")

    fig = px.bar(
        df,
        x="date",
        y="amount",
        color="amount",
        title="Daily Expense Heat"
    )

    st.plotly_chart(fig, use_container_width=True)

# ---------------- SMART INSIGHTS ----------------
if not df.empty:

    st.subheader("🧠 Smart Insights")

    shopping_spend = df[df["category"] == "Shopping"]["amount"].sum()

    if shopping_spend > total_spent * 0.4:
        st.warning("⚠ High shopping expenses detected")

    if total_spent > 3000:
        st.error("🚨 Spending above recommended limit")

    st.info("💡 Tip: Track expenses weekly")

# ---------------- ADVANCED ML FORECAST ----------------
if not df.empty and len(df) > 3:

    st.subheader("🔮 Advanced Expense Forecast")

    df["smoothed"] = df["amount"].rolling(3).mean().fillna(df["amount"])

    df["index"] = np.arange(len(df))

    X = df[["index"]]
    y = df["smoothed"]

    model = LinearRegression()
    model.fit(X, y)

    future_index = np.arange(len(df), len(df) + 7).reshape(-1, 1)
    predictions = model.predict(future_index)

    forecast_df = pd.DataFrame({
        "Future Day": range(1, 8),
        "Predicted Spending": predictions
    })

    st.line_chart(forecast_df.set_index("Future Day"))

# ---------------- ADD EXPENSE ----------------
st.subheader("➕ Add Expense")

date = st.date_input("Date")
category = st.text_input("Category")
amount = st.number_input("Amount", min_value=0)

if st.button("Save Expense"):
    new_row = pd.DataFrame([[date, category, amount]],
                           columns=["date", "category", "amount"])

    df = pd.concat([df, new_row], ignore_index=True)
    df.to_csv("sample_expenses.csv", index=False)

    st.success("Expense saved! Restart app to refresh.")

# ---------------- FINANCE CHATBOT ----------------
st.subheader("🤖 Finance Assistant")

question = st.text_input("Ask finance advice:")

if question:
    q = question.lower()

    if "save" in q:
        st.write("Reduce shopping expenses and automate savings.")

    elif "budget" in q:
        st.write("Set weekly spending limits.")

    else:
        st.write("Track expenses regularly for financial control.")

# ---------------- DATA TABLE ----------------
st.subheader("📄 Expense Records")
st.dataframe(df)
