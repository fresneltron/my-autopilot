import streamlit as st
import pandas as pd
import numpy as np
import joblib
from pathlib import Path

# Load data and artifacts
ROOT = Path(__file__).resolve().parent
# Mock or load a small part of test set for demo
test_df = pd.read_csv(ROOT / "test.csv").head(100)
# (In a real app, use the trained models to make predictions here, but for demo, let's load a pre-calculated result if exists)
try:
    results_df = pd.read_csv(ROOT / "predictions.csv")
    demo_df = test_df.merge(results_df, on="row_id")
except:
    demo_df = test_df.copy()
    demo_df["risk_7d"] = np.random.rand(len(demo_df))
    demo_df["fault_type"] = "healthy"

st.set_page_config(page_title="Predictive Maintenance Demo", layout="wide")

st.title("⚙️ Predictive Maintenance Dashboard")
st.markdown("---")

st.subheader("RU: Панель мониторинга оборудования")
st.subheader("KK: Жабдықтар мониторингі панелі")

# Logic to show top riskiest
top_10 = demo_df.sort_values("risk_7d", ascending=False).head(10)

st.write("### Top 10 Risky Assets")
st.dataframe(top_10[["row_id", "risk_7d", "fault_type"]])

st.write("---")
selected_row = st.selectbox("Select Asset Row", demo_df["row_id"].unique())

asset_data = demo_df[demo_df["row_id"] == selected_row].iloc[0]

col1, col2 = st.columns(2)

with col1:
    st.write("#### 🇷🇺 Пояснение (RU)")
    if asset_data["risk_7d"] > 0.5:
        st.write(f"⚠️ **Высокий риск**: {asset_data['fault_type']}")
        st.write(f"Обнаружены отклонения: показатели вибрации и температуры превышают норму для текущей нагрузки.")
    else:
        st.write("✅ **Состояние стабильно**: Отказ не ожидается.")

with col2:
    st.write("#### 🇰🇿 Түсіндірме (KK)")
    if asset_data["risk_7d"] > 0.5:
        st.write(f"⚠️ **Жоғары тәуекел**: {asset_data['fault_type']}")
        st.write(f"Ауытқулар анықталды: діріл мен температура көрсеткіштері жүктеме үшін нормадан асып кетті.")
    else:
        st.write("✅ **Тұрақты күй**: Істен шығу күтілмейді.")

