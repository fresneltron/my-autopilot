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
    return demo_df

demo_df = load_data()

st.set_page_config(page_title="Predictive Maintenance Demo | Интеллектуальный мониторинг", layout="wide")

st.title("⚙️ Интеллектуальная система предсказательного обслуживания оборудования")
st.markdown("### Predictive Maintenance Expert Demo (RU & KK)")
st.markdown("---")

# Sidebar controls
st.sidebar.header("🎛️ Управление панелью / Басқару")
mode = st.sidebar.radio("Режим отображения / Көрсету режимі", ["⚠️ Топ-10 Рискованных / Қауіпті топ", "🔍 Поиск по Asset ID / Актив бойынша іздеу"])

# Top metrics overview
col_m1, col_m2, col_m3, col_m4 = st.columns(4)
total_assets = demo_df["asset_id"].nunique()
high_risk_count = (demo_df["risk_7d"] > 0.5).sum()
avg_risk = demo_df["risk_7d"].mean()
faulty_types_count = demo_df[demo_df["risk_7d"] > 0.5]["fault_type"].nunique()

col_m1.metric("Всего устройств / Барлығы", total_assets)
col_m2.metric("Высокий риск (>50%) / Жоғары тәуекел", int(high_risk_count))
col_m3.metric("Средний риск / Орташа тәуекел", f"{avg_risk:.1%}")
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

def generate_detailed_explanation(row: pd.Series) -> tuple[str, str]:
    risk = row["risk_7d"]
    fault = row["fault_type"]
    asset_type = row.get("asset_type", "оборудование")
    workshop = row.get("workshop", "Цех")
    bearing_t = row.get("bearing_temp_mean_c", 0)
    ambient_t = row.get("ambient_temp_c", 20)
    vib_mean = row.get("vibration_mean_mm_s", 0)
    vib_high = row.get("vibration_high_mm_s", 0)
    winding_t = row.get("winding_temp_mean_c", 0)
    load = row.get("load_pct", 80)
    current = row.get("current_a", 5)
    nom_curr = row.get("nominal_current_a", 5)
    pressure = row.get("pressure_bar", 0)
    flow = row.get("flow_m3_h", 0)
    dsr = row.get("days_since_repair", 0)

    bearing_over_amb = bearing_t - ambient_t
    winding_over_amb = winding_t - ambient_t

    # RU Explanation
    if risk <= 0.4:
        ru_text = (
            f"✅ **Состояние стабильно (Риск: {risk:.1%})**.\n\n"
            f"• Устройство **{row['asset_id']}** ({asset_type}, {workshop}) работает в штатном режиме.\n"
            f"• Температура подшипника ({bearing_t:.1f}°С) и вибрация ({vib_mean:.2f} мм/с) находятся в пределах допустимой нормы для текущей нагрузки ({load:.1f}%).\n"
            f"• С момента последнего ремонта прошло {int(dsr)} дней."
        )
        kk_text = (
            f"✅ **Тұрақты күй (Тәуекел: {risk:.1%})**.\n\n"
            f"• **{row['asset_id']}** құрылғысы ({asset_type}, {workshop}) қалыпты режимде жұмыс істеуде.\n"
            f"• Подшипник температурасы ({bearing_t:.1f}°С) және діріл ({vib_mean:.2f} мм/с) ағымдағы жүктеме үшін қалыпты шекте ({load:.1f}%).\n"
            f"• Соңғы жөндеуден бері {int(dsr)} күн өтті."
        )
    else:
        fault_name_ru = FAULT_TRANSLATIONS_RU.get(fault, fault)
        fault_name_kk = FAULT_TRANSLATIONS_KK.get(fault, fault)
        
        ru_details = []
        kk_details = []

        if fault == "bearing_wear":
            ru_details.append(f"• Вибрация в высокочастотной зоне повышена до **{vib_high:.2f} мм/с** (превышение порога 0.4 мм/с).")
            ru_details.append(f"• Температура подшипника выше окружающей среды на **+{bearing_over_amb:.1f}°С** (при средней температуре подшипника {bearing_t:.1f}°С и внешней {ambient_t:.1f}°С).")
            ru_details.append(f"• Дней с момента последнего обслуживания: **{int(dsr)}**.")

            kk_details.append(f"• Жоғары жиілік аймағындағы діріл **{vib_high:.2f} мм/с** мәніне дейін өсті (0.4 мм/с шектен асады).")
            kk_details.append(f"• Подшипник температурасы қоршаған ортадан **+{bearing_over_amb:.1f}°С** жоғары (подшипник {bearing_t:.1f}°С, сыртқы орта {ambient_t:.1f}°С).")
            kk_details.append(f"• Соңғы жөндеуден өткен уақыт: **{int(dsr)}** күн.")

        elif fault == "imbalance":
            vib_1x = row.get("vibration_1x_mm_s", 0)
            ru_details.append(f"• Роторная оборотная вибрация (1x) выросла до **{vib_1x:.2f} мм/с** при общей вибрации {vib_mean:.2f} мм/с.")
            ru_details.append(f"• Нагрузка оборудования составляет {load:.1f}%, обороты стабильны около {row.get('rpm', 0):.0f} об/мин.")
            
            kk_details.append(f"• Роторлық айналу дірілі (1x) **{vib_1x:.2f} мм/с** дейін өсті, жалпы діріл {vib_mean:.2f} мм/с.")
            kk_details.append(f"• Жабдық жүктемесі {load:.1f}%, айналым тұрақты {row.get('rpm', 0):.0f} айн/мин.")

        elif fault == "misalignment":
            coupling_t = row.get("coupling_temp_c", 0)
            vib_2x = row.get("vibration_2x_mm_s", 0)
            ru_details.append(f"• Зафиксирован рост удвоенной оборотной вибрации (2x) до **{vib_2x:.2f} мм/с**.")
            ru_details.append(f"• Температура муфты составляет **{coupling_t:.1f}°С** (нагрев относительно окружения).")

            kk_details.append(f"• Екі еселенген айналу дірілінің (2x) өсуі тіркелді: **{vib_2x:.2f} мм/с**.")
            kk_details.append(f"• Муфта температурасы **{coupling_t:.1f}°С** құрайды (қоршаған ортаға қатысты қызу).")

        elif fault == "winding_overheat":
            ru_details.append(f"• Температура обмотки двигателя достигла **{winding_t:.1f}°С** (превышение над средой на **+{winding_over_amb:.1f}°С**).")
            ru_details.append(f"• Ток статора составляет **{current:.2f} А** при номинале {nom_curr:.2f} А и нагрузке {load:.1f}%kit.")

            kk_details.append(f"• Қозғалтқыш орамасының температурасы **{winding_t:.1f}°С** жетті (ортадан артық **+{winding_over_amb:.1f}°С**).")
            kk_details.append(f"• Статор тоғы **{current:.2f} А** номиналды {nom_curr:.2f} А және жүктеме {load:.1f}% кезінде.")

        elif fault == "lubrication_loss":
            ru_details.append(f"• Резкий рост температуры подшипника до **{bearing_t:.1f}°С** при умеренной вибрации ({vib_mean:.2f} мм/с).")
            ru_details.append(f"• Превышение температуры над окружающей средой: **+{bearing_over_amb:.1f}°С**. Требуется смазка подшипникового узла.")

            kk_details.append(f"• Қалыпты діріл кезінде подшипник температурасының күрт өсуі: **{bearing_t:.1f}°С** ({vib_mean:.2f} мм/с).")
            kk_details.append(f"• Қоршаған ортадан температураның артықшылығы: **+{bearing_over_amb:.1f}°С**. Майлау қажет.")

        elif fault == "overload":
            curr_ratio = current / max(nom_curr, 1e-3)
            ru_details.append(f"• Потребляемый ток **{current:.2f} А** ({curr_ratio:.1%} от номинала {nom_curr:.2f} А).")
            ru_details.append(f"• Нагрузка оборудования достигла **{load:.1f}%** при высокой рабочей температуре.")

            kk_details.append(f"• Тұтынылатын ток **{current:.2f} А** (номиналдың {curr_ratio:.1%}%).")
            kk_details.append(f"• Жабдық жүктемесі **{load:.1f}%** жетті.")

        elif fault == "cavitation":
            ru_details.append(f"• Давление насоса упало до **{pressure:.2f} бар** при расходе **{flow:.2f} м³/ч**.")
            ru_details.append(f"• Наблюдается нестабильность гидравлического потока и рост высокочастотной вибрации ({vib_high:.2f} мм/с).")

            kk_details.append(f"• Сорғы қысымы **{pressure:.2f} бар** дейін төмендеді, шығыны **{flow:.2f} м³/ч**.")
            kk_details.append(f"• Гидравликалық ағынның тұрақсыздығы және жоғары жиілікті діріл байқалады ({vib_high:.2f} мм/с).")
        else:
            ru_details.append("• Зафиксированы комплексные отклонения режимных параметров.")
            kk_details.append("• Кешенді режимдік ауытқулар тіркелді.")

        ru_text = (
            f"⚠️ **ВНИМАНИЕ: Высокий риск отказа ({risk:.1%})**\n\n"
            f"• **Вероятный тип неисправности**: {fault_name_ru}\n"
            f"• **Объект**: Устройство **{row['asset_id']}** ({asset_type}, цех {workshop})\n\n"
            + "\n".join(ru_details) + "\n\n"
            f"💡 **Рекомендация инженеру**: Срочно включить устройство в план внеочередного осмотра на этой неделе."
        )
        kk_text = (
            f"⚠️ **НАЗАР АУДАРЫҢЫЗ: Істен шығу қаупі жоғары ({risk:.1%})**\n\n"
            f"• **Ықтимал ақау түрі**: {fault_name_kk}\n"
            f"• **Нысан**: **{row['asset_id']}** құрылғысы ({asset_type}, {workshop} цехы)\n\n"
            + "\n".join(kk_details) + "\n\n"
            f"💡 **Инженерге ұсыныс**: Осы аптада құрылғыны кезектен тыс тексеру жоспарына енгізу қажет."
        )

    return ru_text, kk_text

if mode == "⚠️ Топ-10 Рискованных / Қауіпті топ":
    st.subheader("🚨 Топ-10 устройств с наивысшим риском отказа в ближайшие 7 дней")
    top_10 = demo_df.sort_values("risk_7d", ascending=False).head(10)
    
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
    selected_row = demo_df[demo_df["row_id"] == selected_row_id].iloc[0]

else:
    st.subheader("🔍 Поиск устройства по Asset ID / Asset ID бойынша іздеу")
    search_id = st.text_input("Введите Asset ID (например, A0001):", "A0001")
    matched = demo_df[demo_df["asset_id"].str.contains(search_id, case=False, na=False)]
    if len(matched) == 0:
        st.warning("Устройства не найдены. Выберите из списка ниже.")
        selected_row = demo_df.iloc[0]
    else:
        selected_row_id = st.selectbox("Выберите строку для анализа:", matched["row_id"].unique())
        selected_row = demo_df[demo_df["row_id"] == selected_row_id].iloc[0]

st.markdown("---")

# Display asset specs
spec_col1, spec_col2, spec_col3, spec_col4 = st.columns(4)
spec_col1.metric("Asset ID", selected_row["asset_id"])
spec_col2.metric("Тип / Түрі", selected_row["asset_type"])
spec_col3.metric("Цех", selected_row.get("workshop", "N/A"))
spec_col4.metric("Дата / Күні", selected_row["date"])

col_ru, col_kk = st.columns(2)
ru_explanation, kk_explanation = generate_detailed_explanation(selected_row)

with col_ru:
    st.markdown("### 🇷🇺 Пояснение для инженера (RU)")
    st.markdown(ru_explanation)

with col_kk:
    st.markdown("### 🇰🇿 Инженерге арналған түсіндірме (KK)")
    st.markdown(kk_explanation)

st.markdown("---")
st.subheader("📊 Телеметрия и физические датчики / Телеметрия және датчик көрсеткіштері")

# Metrics cards for sensors
sc1, sc2, sc3, sc4, sc5 = st.columns(5)
sc1.metric("Температура подшипника", f"{selected_row.get('bearing_temp_mean_c', 0):.1f} °C", f"max {selected_row.get('bearing_temp_max_c', 0):.1f}°C")
sc2.metric("Вибрация (средняя)", f"{selected_row.get('vibration_mean_mm_s', 0):.2f} mm/s", f"вч {selected_row.get('vibration_high_mm_s', 0):.2f}")
sc3.metric("Температура обмотки", f"{selected_row.get('winding_temp_mean_c', 0):.1f} °C")
sc4.metric("Нагрузка", f"{selected_row.get('load_pct', 0):.1f} %", f"ток {selected_row.get('current_a', 0):.1f}А")
sc5.metric("Дней без ремонта", f"{int(selected_row.get('days_since_repair', 0))} дней")

# Historical chart for this asset in test
asset_history = demo_df[demo_df["asset_id"] == selected_row["asset_id"]].sort_values("date")
if len(asset_history) > 1:
    st.markdown("#### Динамика температуры и вибрации по дням / Күндер бойынша температура мен діріл динамикасы")
    chart_data = asset_history.set_index("date")[["bearing_temp_mean_c", "vibration_mean_mm_s", "load_pct"]]
    st.line_chart(chart_data)
else:
    st.info("Исторические данные за несколько дней для данного актива в текущей выборке ограничены.")
