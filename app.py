import streamlit as st
import pandas as pd
import numpy as np
import joblib
from pathlib import Path

# Load data and artifacts
ROOT = Path(__file__).resolve().parent

@st.cache_data
def load_data():
    test_df = pd.read_csv(ROOT / "test.csv")
    assets_df = pd.read_csv(ROOT / "assets.csv")
    try:
        results_df = pd.read_csv(ROOT / "predictions.csv")
        demo_df = test_df.merge(results_df, on="row_id", how="left")
    except Exception:
        demo_df = test_df.copy()
        demo_df["risk_7d"] = 0.0
        demo_df["fault_type"] = "healthy"
    demo_df = demo_df.merge(assets_df, on="asset_id", how="left", suffixes=("", "_asset"))
    
    # Ensure date is sorted properly
    demo_df["date"] = pd.to_datetime(demo_df["date"])
    demo_df = demo_df.sort_values(["asset_id", "date"]).reset_index(drop=True)
    return demo_df

demo_df = load_data()

st.set_page_config(page_title="Predictive Maintenance Demo | Интеллектуальный мониторинг", layout="wide")

st.title("⚙️ Интеллектуальная система предсказательного обслуживания оборудования")
st.markdown("### Predictive Maintenance Expert Dashboard (RU & KK) — GitHub Issue #10")
st.markdown("---")

# Sidebar controls & Date selector
st.sidebar.header("🎛️ Управление панелью / Басқару")
mode = st.sidebar.radio("Режим отображения / Көрсету режимі", ["⚠️ Топ-10 по дате / Күн бойынша Топ-10", "🔍 Поиск по Asset ID / Актив бойынша іздеу"])

unique_dates = sorted(demo_df["date"].dropna().dt.strftime("%Y-%m-%d").unique())
if len(unique_dates) > 0:
    default_date_idx = len(unique_dates) - 1 # latest date by default
    selected_date_str = st.sidebar.selectbox("📅 Выберите дату прогноза / Болжам күнін таңдаңыз", unique_dates, index=default_date_idx)
    selected_date = pd.to_datetime(selected_date_str)
else:
    selected_date = pd.to_datetime("2026-09-08")

# Filter dataset for selected date (strictly causal past history available for deltas)
date_filtered_df = demo_df[demo_df["date"] == selected_date].copy()

# Top metrics overview for the selected date
col_m1, col_m2, col_m3, col_m4 = st.columns(4)
total_assets_day = date_filtered_df["asset_id"].nunique()
high_risk_count = (date_filtered_df["risk_7d"] > 0.5).sum()
avg_risk = date_filtered_df["risk_7d"].mean() if len(date_filtered_df) > 0 else 0.0
faulty_types_count = date_filtered_df[date_filtered_df["risk_7d"] > 0.5]["fault_type"].nunique()

col_m1.metric("Активных устройств / Белсенді", total_assets_day)
col_m2.metric("Высокий риск (>50%) / Жоғары тәуекел", int(high_risk_count))
col_m3.metric("Средний риск дня / Орташа тәуекел", f"{avg_risk:.1%}")
col_m4.metric("Типов аномалий / Ақау түрлері", int(faulty_types_count))

st.markdown("---")

FAULT_TRANSLATIONS_RU = {
    "bearing_wear": "Износ подшипника (Bearing Wear)",
    "imbalance": "Дисбаланс ротора (Rotor Imbalance)",
    "misalignment": "Расцентровка валов (Misalignment)",
    "winding_overheat": "Перегрев обмотки (Winding Overheat)",
    "lubrication_loss": "Потеря смазки (Lubrication Loss)",
    "overload": "Перегрузка (Overload)",
    "cavitation": "Кавитация насоса (Pump Cavitation)",
    "healthy": "Исправно (Healthy)",
}

FAULT_TRANSLATIONS_KK = {
    "bearing_wear": "Подшипниктің тозуы (Bearing Wear)",
    "imbalance": "Ротордың теңгерімсіздігі (Rotor Imbalance)",
    "misalignment": "Біліктердің сәйкессіздігі (Misalignment)",
    "winding_overheat": "Ораманың қызып кетуі (Winding Overheat)",
    "lubrication_loss": "Майлаудың жоғалуы (Lubrication Loss)",
    "overload": "Шамадан тыс жүктеме (Overload)",
    "cavitation": "Сорғы кавитациясы (Pump Cavitation)",
    "healthy": "Тұрақты / Ақау жоқ (Healthy)",
}

def compute_trend_deltas(asset_id: str, current_date: pd.Timestamp):
    """Compute 7d and 14d deltas causally using historical records <= current_date."""
    history = demo_df[(demo_df["asset_id"] == asset_id) & (demo_df["date"] <= current_date)].sort_values("date")
    if len(history) == 0:
        return {}
    
    current_row = history.iloc[-1]
    deltas = {}
    
    # Find row ~7 days ago and ~14 days ago if available
    date_7d_target = current_date - pd.Timedelta(days=7)
    date_14d_target = current_date - pd.Timedelta(days=14)
    
    history_7d = history[history["date"] <= date_7d_target]
    history_14d = history[history["date"] <= date_14d_target]
    
    row_7d = history_7d.iloc[-1] if len(history_7d) > 0 else history.iloc[0]
    row_14d = history_14d.iloc[-1] if len(history_14d) > 0 else history.iloc[0]
    
    # Deltas
    vib_high_curr = current_row.get("vibration_high_mm_s", 0) or 0
    vib_high_prev7 = row_7d.get("vibration_high_mm_s", 0) or 0
    deltas["vib_high_delta"] = vib_high_curr - vib_high_prev7
    deltas["vib_high_pct"] = (deltas["vib_high_delta"] / max(vib_high_prev7, 1e-3)) * 100
    
    bearing_t_curr = current_row.get("bearing_temp_mean_c", 0) or 0
    bearing_t_prev7 = row_7d.get("bearing_temp_mean_c", 0) or 0
    deltas["bearing_temp_delta_7d"] = bearing_t_curr - bearing_t_prev7
    
    load_curr = current_row.get("load_pct", 80) or 80
    ambient_curr = current_row.get("ambient_temp_c", 20) or 20
    expected_temp_norm = ambient_curr + 0.35 * load_curr # load normalized expected rise
    deltas["temp_excess"] = bearing_t_curr - expected_temp_norm
    
    return deltas

def generate_detailed_explanation(row: pd.Series, deltas: dict) -> tuple[str, str]:
    risk = row["risk_7d"]
    fault = row["fault_type"]
    asset_type = row.get("asset_type", "оборудование")
    workshop = row.get("workshop", "Цех")
    bearing_t = row.get("bearing_temp_mean_c", 0) or 0
    ambient_t = row.get("ambient_temp_c", 20) or 20
    vib_mean = row.get("vibration_mean_mm_s", 0) or 0
    vib_high = row.get("vibration_high_mm_s", 0) or 0
    winding_t = row.get("winding_temp_mean_c", 0) or 0
    load = row.get("load_pct", 80) or 80
    current = row.get("current_a", 5) or 5
    nom_curr = row.get("nominal_current_a", 5) or 5
    pressure = row.get("pressure_bar", 0) or 0
    flow = row.get("flow_m3_h", 0) or 0
    dsr = row.get("days_since_repair", 0) or 0

    bearing_over_amb = bearing_t - ambient_t
    winding_over_amb = winding_t - ambient_t
    
    vib_high_delta = deltas.get("vib_high_delta", 0.0)
    vib_pct = deltas.get("vib_high_pct", 0.0)
    temp_delta = deltas.get("bearing_temp_delta_7d", 0.0)
    temp_excess = deltas.get("temp_excess", 0.0)

    # RU Explanation
    if risk <= 0.4:
        ru_text = (
            f"✅ **Состояние стабильно (Риск: {risk:.1%})** на дату **{row['date'].strftime('%Y-%m-%d')}**.\n\n"
            f"• Устройство **{row['asset_id']}** ({asset_type}, {workshop}) работает в штатном режиме.\n"
            f"• Температура подшипника ({bearing_t:.1f}°С, динамика за 7 дней: {temp_delta:+.1f}°С) и вибрация ({vib_mean:.2f} мм/с) в норме для нагрузки ({load:.1f}%).\n"
            f"• Дней с момента последнего ремонта: **{int(dsr)}**."
        )
        kk_text = (
            f"✅ **Тұрақты күй (Тәуекел: {risk:.1%})** — **{row['date'].strftime('%Y-%m-%d')}** күніне.\n\n"
            f"• **{row['asset_id']}** құрылғысы ({asset_type}, {workshop}) қалыпты режимде жұмыс істеуде.\n"
            f"• Подшипник температурасы ({bearing_t:.1f}°С, 7 күндегі өзгеріс: {temp_delta:+.1f}°С) және діріл ({vib_mean:.2f} мм/с) жүктемеге сай ({load:.1f}%).\n"
            f"• Соңғы жөндеуден бері **{int(dsr)}** күн өтті."
        )
    else:
        fault_name_ru = FAULT_TRANSLATIONS_RU.get(fault, fault)
        fault_name_kk = FAULT_TRANSLATIONS_KK.get(fault, fault)
        
        ru_details = []
        kk_details = []

        if fault == "bearing_wear":
            ru_details.append(f"• Высокочастотная вибрация выросла на **+{vib_high_delta:.2f} мм/с** за 7 дней (текущее значение: **{vib_high:.2f} мм/с**, рост на {vib_pct:.0f}%).")
            ru_details.append(f"• Температура подшипника увеличилась на **+{temp_delta:.1f}°C** относительно 7-дневной нормы для текущей нагрузки {load:.1f}% (превышение расчетного фона на +{temp_excess:.1f}°C).")
            ru_details.append(f"• Дней с момента последнего ремонта: **{int(dsr)}** (нарастание механического износа).")

            kk_details.append(f"• Жоғары жиілікті діріл соңғы 7 күнде **+{vib_high_delta:.2f} мм/с** артты (ағымдағы мәні: **{vib_high:.2f} мм/с**, қалыптан {vib_pct:.0f}% өсім).")
            kk_details.append(f"• Подшипник температурасы ағымдағы {load:.1f}% жүктеме үшін 7 күндік қалыптан **+{temp_delta:.1f}°C** өсті (фондық нормадан +{temp_excess:.1f}°C асып түсу).")
            kk_details.append(f"• Соңғы жөндеуден кейін **{int(dsr)}** күн өтті (механикалық тозудың үдеуі).")

        elif fault == "imbalance":
            vib_1x = row.get("vibration_1x_mm_s", 0) or 0
            ru_details.append(f"• Оборотная вибрация ротора (1x) увеличилась на **+{vib_high_delta:.2f} мм/с** за 7 дней (текущая 1x вибрация: **{vib_1x:.2f} мм/с**).")
            ru_details.append(f"• Нагрузка оборудования стабильна на уровне **{load:.1f}%**, обороты: **{row.get('rpm', 0):.0f} об/мин**.")
            
            kk_details.append(f"• Ротордың айналу дірілі (1x) соңғы 7 күнде **+{vib_high_delta:.2f} мм/с** өсті (ағымдағы 1x діріл: **{vib_1x:.2f} мм/с**).")
            kk_details.append(f"• Жабдық жүктемесі **{load:.1f}%** деңгейінде тұрақты, айналым: **{row.get('rpm', 0):.0f} айн/мин**.")

        elif fault == "misalignment":
            coupling_t = row.get("coupling_temp_c", 0) or 0
            vib_2x = row.get("vibration_2x_mm_s", 0) or 0
            ru_details.append(f"• Удвоенная оборотная вибрация (2x) выросла до **{vib_2x:.2f} мм/с** (рост за 7 дней на **+{vib_high_delta:.2f} мм/с**).")
            ru_details.append(f"• Температура муфты повысилась до **{coupling_t:.1f}°С** из-за перекоса валов.")

            kk_details.append(f"• Екі еселенген айналу дірілі (2x) **{vib_2x:.2f} мм/с** жетті (7 күндегі өсім **+{vib_high_delta:.2f} мм/с**).")
            kk_details.append(f"• Біліктердің қисаюы салдарынан муфта температурасы **{coupling_t:.1f}°С** дейін көтерілді.")

        elif fault == "winding_overheat":
            ru_details.append(f"• Температура обмотки двигателя достигла **{winding_t:.1f}°С** (превышение среды на **+{winding_over_amb:.1f}°С**, рост за 7 дней на **+{temp_delta:.1f}°С**).")
            ru_details.append(f"• Ток статора составляет **{current:.2f} А** при номинале {nom_curr:.2f} А и нагрузке {load:.1f}%.")

            kk_details.append(f"• Қозғалтқыш орамасының температурасы **{winding_t:.1f}°С** жетті (ортадан артық **+{winding_over_amb:.1f}°С**, 7 күндегі өсім **+{temp_delta:.1f}°С**).")
            kk_details.append(f"• Статор тоғы **{current:.2f} А** номиналды {nom_curr:.2f} А және жүктеме {load:.1f}% кезінде.")

        elif fault == "lubrication_loss":
            ru_details.append(f"• Температура подшипника выросла на **+{temp_delta:.1f}°С** за 7 дней до **{bearing_t:.1f}°С** при умеренной вибрации ({vib_mean:.2f} мм/с).")
            ru_details.append(f"• Превышение температуры над нормой для нагрузки {load:.1f}% составляет **+{temp_excess:.1f}°С**. Требуется смазка.")

            kk_details.append(f"• Қалыпты діріл кезінде подшипник температурасы 7 күнде **+{temp_delta:.1f}°С** өсіп, **{bearing_t:.1f}°С** жетті ({vib_mean:.2f} мм/с).")
            kk_details.append(f"• {load:.1f}% жүктеме үшін қалыптан температураның артықшылығы **+{temp_excess:.1f}°С**. Майлау қажет.")

        elif fault == "overload":
            curr_ratio = current / max(nom_curr, 1e-3)
            ru_details.append(f"• Потребляемый ток увеличился до **{current:.2f} А** (**{curr_ratio:.1%}** от номинала {nom_curr:.2f} А).")
            ru_details.append(f"• Нагрузка оборудования выросла до **{load:.1f}%**, температура выше расчетной на **+{temp_excess:.1f}°С**.")

            kk_details.append(f"• Тұтынылатын ток **{current:.2f} А** дейін өсті (номиналдың **{curr_ratio:.1%}**).")
            kk_details.append(f"• Жабдық жүктемесі **{load:.1f}%** жетті, температура есептелгеннен **+{temp_excess:.1f}°С** жоғары.")

        elif fault == "cavitation":
            ru_details.append(f"• Давление насоса упало до **{pressure:.2f} бар** при расходе **{flow:.2f} м³/ч**.")
            ru_details.append(f"• Высокочастотная вибрация возросла на **+{vib_high_delta:.2f} мм/с** за 7 дней (текущая: **{vib_high:.2f} мм/с**).")

            kk_details.append(f"• Сорғы қысымы **{pressure:.2f} бар** дейін төмендеді, шығыны **{flow:.2f} м³/ч**.")
            kk_details.append(f"• Жоғары жиілікті діріл соңғы 7 күнде **+{vib_high_delta:.2f} мм/с** өсті (ағымдағы: **{vib_high:.2f} мм/с**).")
        else:
            ru_details.append(f"• Зафиксированы комплексные отклонения режимных параметров на дату {row['date'].strftime('%Y-%m-%d')}.")
            kk_details.append(f"• {row['date'].strftime('%Y-%m-%d')} күні кешенді режимдік ауытқулар тіркелді.")

        ru_text = (
            f"⚠️ **ВНИМАНИЕ: Высокий риск отказа ({risk:.1%})** на дату **{row['date'].strftime('%Y-%m-%d')}**\n\n"
            f"• **Вероятный тип неисправности**: {fault_name_ru}\n"
            f"• **Объект**: Устройство **{row['asset_id']}** ({asset_type}, цех {workshop})\n\n"
            + "\n".join(ru_details) + "\n\n"
            f"💡 **Рекомендация инженеру**: Срочно включить устройство в план внеочередного осмотра на этой неделе."
        )
        kk_text = (
            f"⚠️ **НАЗАР АУДАРЫҢЫЗ: Істен шығу қаупі жоғары ({risk:.1%})** — **{row['date'].strftime('%Y-%m-%d')}**\n\n"
            f"• **Ықтимал ақау түрі**: {fault_name_kk}\n"
            f"• **Нысан**: **{row['asset_id']}** құрылғысы ({asset_type}, {workshop} цехы)\n\n"
            + "\n".join(kk_details) + "\n\n"
            f"💡 **Инженерге ұсыныс**: Осы аптада құрылғыны кезектен тыс тексеру жоспарына енгізу қажет."
        )

    return ru_text, kk_text

if mode == "⚠️ Топ-10 по дате / Күн бойынша Топ-10":
    st.subheader(f"🚨 Топ-10 рискованных устройств на дату: {selected_date.strftime('%Y-%m-%d')}")
    
    if len(date_filtered_df) == 0:
        st.warning("Нет данных для выбранной даты.")
        st.stop()
        
    top_10 = date_filtered_df.sort_values("risk_7d", ascending=False).drop_duplicates(subset=["asset_id"]).head(10)
    
    display_cols = ["row_id", "asset_id", "asset_type", "workshop", "risk_7d", "fault_type", "bearing_temp_mean_c", "vibration_mean_mm_s", "load_pct"]
    st.dataframe(top_10[display_cols].style.format({
        "risk_7d": "{:.1%}",
        "bearing_temp_mean_c": "{:.1f}°C",
        "vibration_mean_mm_s": "{:.2f} mm/s",
        "load_pct": "{:.1f}%"
    }), use_container_width=True)

    st.markdown("---")
    st.subheader("🔍 Детальный разбор выбранного устройства / Толық талдау")
    selected_row_id = st.selectbox("Выберите ID строки / Жол идентификаторын таңдаңыз", top_10["row_id"].unique())
    selected_row = date_filtered_df[date_filtered_df["row_id"] == selected_row_id].iloc[0]

else:
    st.subheader("🔍 Поиск устройства по Asset ID / Asset ID бойынша іздеу")
    search_id = st.text_input("Введите Asset ID (например, A0001):", "A0001")
    matched = demo_df[demo_df["asset_id"].str.contains(search_id, case=False, na=False)]
    if len(matched) == 0:
        st.warning("Устройства не найдены.")
        selected_row = demo_df.iloc[0]
    else:
        # Allow selecting date for this specific asset from its history <= selected_date
        asset_history_available = matched[matched["date"] <= selected_date]
        if len(asset_history_available) == 0:
            asset_history_available = matched
        selected_row_id = st.selectbox("Выберите дату/строку для анализа:", asset_history_available["row_id"].unique())
        selected_row = matched[matched["row_id"] == selected_row_id].iloc[0]

st.markdown("---")

# Display asset specs
spec_col1, spec_col2, spec_col3, spec_col4 = st.columns(4)
spec_col1.metric("Asset ID", selected_row["asset_id"])
spec_col2.metric("Тип / Түрі", selected_row["asset_type"])
spec_col3.metric("Цех", selected_row.get("workshop", "N/A"))
spec_col4.metric("Дата / Күні", selected_row["date"].strftime('%Y-%m-%d'))

# Compute dynamic deltas causally up to selected date
deltas = compute_trend_deltas(selected_row["asset_id"], selected_row["date"])

col_ru, col_kk = st.columns(2)
ru_explanation, kk_explanation = generate_detailed_explanation(selected_row, deltas)

with col_ru:
    st.markdown("### 🇷🇺 Пояснение для инженера (RU)")
    st.markdown(ru_explanation)

with col_kk:
    st.markdown("### 🇰🇿 Инженерге арналған түсіндірме (KK)")
    st.markdown(kk_explanation)

st.markdown("---")
st.subheader("📊 Телеметрия и причинно-следственная динамика / Телеметрия динамикасы (<= t)")

# Metrics cards for sensors with delta indicators
sc1, sc2, sc3, sc4, sc5 = st.columns(5)
sc1.metric("Температура подшипника", f"{selected_row.get('bearing_temp_mean_c', 0):.1f} °C", f"{deltas.get('bearing_temp_delta_7d', 0):+.1f}°C за 7д")
sc2.metric("Вибрация (высокочастотная)", f"{selected_row.get('vibration_high_mm_s', 0):.2f} mm/s", f"{deltas.get('vib_high_delta', 0):+.2f} за 7д")
sc3.metric("Температура обмотки", f"{selected_row.get('winding_temp_mean_c', 0):.1f} °C")
sc4.metric("Нагрузка", f"{selected_row.get('load_pct', 0):.1f} %", f"ток {selected_row.get('current_a', 0):.1f}А")
sc5.metric("Дней без ремонта", f"{int(selected_row.get('days_since_repair', 0))} дней")

# Strictly causal historical chart (render points <= selected_row["date"] only)
asset_history = demo_df[
    (demo_df["asset_id"] == selected_row["asset_id"]) & 
    (demo_df["date"] <= selected_row["date"])
].sort_values("date")

if len(asset_history) > 1:
    st.markdown(f"#### Динамика датчиков для {selected_row['asset_id']} по состоянию на {selected_row['date'].strftime('%Y-%m-%d')}")
    chart_data = asset_history.set_index("date")[["bearing_temp_mean_c", "vibration_mean_mm_s", "load_pct"]]
    st.line_chart(chart_data)
else:
    st.info("Недостаточно прецедентной истории за предыдущие дни для построения графика.")
