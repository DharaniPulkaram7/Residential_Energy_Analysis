from analytics import load_energy_data, visualize_daily_usage, usage_by_appliances, hourly_pattern
import streamlit as st
from prophet import Prophet
import plotly.graph_objs as go

st.set_page_config(page_title="AI Smart Home Energy Console", layout="wide")

# === Header === #
st.markdown("<h1 style='text-align:center;'>🏡 AI Smart Home Energy Console</h1>", unsafe_allow_html=True)
st.markdown("<h3 style='text-align:center;'> Detect ● Forecast ● Optimize ⚙</h3>", unsafe_allow_html=True)

# === Load Data === #
df = load_energy_data()

# === Metrics Cards === #
col1, col2, col3 = st.columns(3)
with col1:
    st.markdown(f"<div class='metric-box'><h4>Total Energy Used</h4><h2>{round(df['total_usage'].sum(), 2)} kWh</h2></div>", unsafe_allow_html=True)
with col2:
    avg_day = round(df.groupby(df['timestamp'].dt.date)['total_usage'].sum().mean(), 2)
    st.markdown(f"<div class='metric-box'><h4>Average Daily Usage</h4><h2>{avg_day} kWh</h2></div>", unsafe_allow_html=True)
with col3:
    ac_pct = round((df['ac_usage'].sum() / df['total_usage'].sum()) * 100, 1)
    st.markdown(f"<div class='metric-box'><h4>AC Usage Contribution</h4><h2>{ac_pct}%</h2></div>", unsafe_allow_html=True)

# === Visualizations === #
st.markdown("## 📈 Daily Usage Trend")
st.pyplot(visualize_daily_usage(df))

st.markdown("## 🛠️ Appliance-wise Energy Usage")
st.pyplot(usage_by_appliances(df))

st.markdown("## ⏰ Hourly Usage Pattern")
st.pyplot(hourly_pattern(df))

# === Forecast Section === #
st.markdown("## 🔮 Forecast: Energy Usage")

# --- Forecast Days Slider --- #
forecast_days = st.slider("Select number of days to forecast (1 to 30)", min_value=1, max_value=35, value=7)

if forecast_days > 30:
    st.warning("❌ We can't predict more than 30 days. Please select 30 or fewer days.")
else:
    # Prepare data for Prophet
    df_forecast = df[['timestamp', 'total_usage']].copy()
    df_forecast.rename(columns={'timestamp': 'ds', 'total_usage': 'y'}, inplace=True)
    df_forecast = df_forecast.groupby('ds').sum().reset_index()

    # Fit Prophet model
    model = Prophet(daily_seasonality=True)
    model.fit(df_forecast)

    # Predict next N days
    future = model.make_future_dataframe(periods=forecast_days)
    forecast = model.predict(future)

    # Extract forecasted range
    future_data = forecast[['ds', 'yhat']].tail(forecast_days).copy()
    future_data['yhat'] = future_data['yhat'].apply(lambda x: round(x, 2))

    # Forecast Plot
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=future_data['ds'],
        y=future_data['yhat'],
        mode='lines+markers',
        name='Predicted Usage',
        line=dict(color='royalblue', width=2)
    ))

    fig.update_layout(
        title=f"🔮 Predicted Energy Usage: Next {forecast_days} Days",
        xaxis_title="Date",
        yaxis_title="kWh",
        width=800,
        height=350,
        margin=dict(l=40, r=40, t=40, b=40)
    )

    st.plotly_chart(fig, use_container_width=True)
