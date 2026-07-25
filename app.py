import streamlit as st
import pandas as pd
import joblib

st.set_page_config(
    page_title="Retail Sales Forecasting",
    page_icon="📈",
    layout="wide"
)

@st.cache_resource
def load_model():
    return joblib.load("RetailSalesForecast.pkl")

model = load_model()

st.title("📈 Retail Sales Forecasting & Demand Prediction")
st.markdown("Predict weekly retail sales using the trained XGBoost model.")

st.sidebar.header("Input Features")

store = st.sidebar.number_input("Store", 1, 50, 1)
dept = st.sidebar.number_input("Department", 1, 100, 1)

type_store = st.sidebar.selectbox(
    "Store Type",
    ["A", "B", "C"]
)

type_map = {
    "A": 0,
    "B": 1,
    "C": 2
}

type_value = type_map[type_store]

size = st.sidebar.number_input(
    "Store Size",
    value=151315
)

temperature = st.sidebar.number_input(
    "Temperature",
    value=70.0
)

fuel_price = st.sidebar.number_input(
    "Fuel Price",
    value=3.5
)
cpi = st.sidebar.number_input(
    "CPI",
    value=220.0
)

unemployment = st.sidebar.number_input(
    "Unemployment",
    value=7.0
)

holiday = st.sidebar.selectbox(
    "Is Holiday?",
    [0, 1]
)

year = st.sidebar.number_input(
    "Year",
    min_value=2010,
    max_value=2035,
    value=2012
)

month = st.sidebar.slider(
    "Month",
    1,
    12,
    6
)

week = st.sidebar.slider(
    "Week",
    1,
    53,
    25
)

day = st.sidebar.slider(
    "Day",
    1,
    31,
    15
)

dayofweek = st.sidebar.slider(
    "Day Of Week",
    0,
    6,
    2
)

lag1 = st.sidebar.number_input(
    "Lag 1 Sales",
    value=20000.0
)

rolling4 = st.sidebar.number_input(
    "Rolling Mean (4 Weeks)",
    value=21000.0
)
if st.button("🔮 Predict Weekly Sales", use_container_width=True):

    input_df = pd.DataFrame({
        "Store": [store],
        "Dept": [dept],
        "Type": [type_value],
        "Size": [size],
        "Temperature": [temperature],
        "Fuel_Price": [fuel_price],
        "CPI": [cpi],
        "Unemployment": [unemployment],
        "IsHoliday": [holiday],
        "Year": [year],
        "Month": [month],
        "Week": [week],
        "Day": [day],
        "DayOfWeek": [dayofweek],
        "Lag_1": [lag1],
        "Rolling_Mean_4": [rolling4]
    })

    prediction = model.predict(input_df)[0]

    st.success(f"📊 Predicted Weekly Sales: ${prediction:,.2f}")

    st.subheader("Input Summary")
    st.dataframe(input_df, use_container_width=True)
st.markdown("---")

st.info(
    """
    📌 **About This Project**

    This project predicts weekly retail sales using an XGBoost Machine Learning model.

    **Model:** XGBoost Regressor
    **Problem:** Retail Sales Forecasting
    **Developer:** Vaibhav Mishra
    """
)

try:
    pass
except Exception as e:
    st.error(f"Error: {e}")

st.markdown("---")

st.caption(
    "Built with ❤️ using Python, XGBoost and Streamlit"
)
