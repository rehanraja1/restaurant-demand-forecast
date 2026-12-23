import json, datetime as dt
from pathlib import Path
import joblib, holidays
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
st.set_page_config(page_title="Restaurant Demand Forecaster", page_icon="🍽️", layout="wide")

@st.cache_resource
def load():
    meta = json.load(open(ROOT / "models" / "metadata.json"))
    reg = joblib.load(ROOT / "models" / "regressor.joblib")
    clf = joblib.load(ROOT / "models" / "classifier.joblib")
    return meta, reg, clf

meta, reg, clf = load()
FEATS = meta["features"]
IN_HOLIDAYS = holidays.India(years=range(2023, 2031))
COLORS = {"Low": "#2e7d32", "Normal": "#f9a825", "High": "#c62828"}

def make_row(date, hour, temp, rain, promo, event):
    return {"hour": hour, "day_of_week": date.weekday(), "month": date.month,
            "is_weekend": int(date.weekday() >= 5), "is_holiday": int(date in IN_HOLIDAYS),
            "temperature": temp, "rain_mm": rain, "is_promo": int(promo), "is_event": int(event)}

st.title("🍽️ Restaurant Demand Forecaster")
st.caption("Predicts incoming orders per hour (regression) and the demand level Low / Normal / High (classification). Trained on synthetic data.")

tab1, tab2, tab3 = st.tabs(["🔮 Predict", "📈 Full-day forecast", "✅ Model verification"])

with st.sidebar:
    st.header("Scenario")
    date = st.date_input("Date", dt.date.today())
    temp = st.slider("Temperature (°C)", 10.0, 45.0, 28.0, 0.5)
    rain = st.slider("Rain (mm/hour)", 0.0, 30.0, 0.0, 0.5)
    promo = st.checkbox("Promotion running")
    event = st.checkbox("Local event nearby")
    if date in IN_HOLIDAYS:
        st.info("Public holiday: " + str(IN_HOLIDAYS.get(date)))

with tab1:
    hour = st.slider("Hour of day (restaurant open 10:00-22:00)", 10, 22, 13)
    X = pd.DataFrame([make_row(date, hour, temp, rain, promo, event)])[FEATS]
    orders = max(0.0, float(reg.predict(X)[0]))
    level = clf.predict(X)[0]
    proba = dict(zip(clf.classes_, clf.predict_proba(X)[0]))
    c1, c2 = st.columns(2)
    c1.metric("Expected orders this hour", f"{orders:.0f}")
    c2.markdown(f"### Demand level: <span style='color:{COLORS[level]}'>{level}</span>", unsafe_allow_html=True)
    st.write("Class probabilities")
    st.bar_chart(pd.Series({k: proba.get(k, 0.0) for k in ["Low", "Normal", "High"]}))
    st.caption(f"Low <= {meta['q_low']:.0f} orders/hour, High > {meta['q_high']:.0f} orders/hour (training-set terciles).")

with tab2:
    rows = [make_row(date, h, temp, rain, promo, event) for h in range(10, 23)]
    Xd = pd.DataFrame(rows)[FEATS]
    out = pd.DataFrame({"Hour": [f"{h:02d}:00" for h in range(10, 23)],
                        "Predicted orders": reg.predict(Xd).clip(0).round(1),
                        "Demand level": clf.predict(Xd)})
    st.bar_chart(out.set_index("Hour")["Predicted orders"])
    st.dataframe(out, use_container_width=True, hide_index=True)
    st.write("Expected total orders for the day: **" + str(int(out["Predicted orders"].sum())) + "**")

with tab3:
    st.subheader("Held-out test set (last 90 days, never seen in training)")
    best_r, best_c = meta["best_regressor"], meta["best_classifier"]
    m = meta["reg_metrics"][best_r]; k = meta["clf_metrics"][best_c]
    a, b, c, d = st.columns(4)
    a.metric("MAE (orders/hr)", f"{m['MAE']:.2f}"); b.metric("R²", f"{m['R2']:.3f}")
    c.metric("Accuracy", f"{k['Accuracy']:.3f}"); d.metric("Macro F1", f"{k['F1_macro']:.3f}")
    st.caption(f"Best regressor: {best_r} | best classifier: {best_c}")
    st.write("Regression model comparison"); st.dataframe(pd.DataFrame(meta["reg_metrics"]).T.round(3))
    st.write("Classification model comparison"); st.dataframe(pd.DataFrame(meta["clf_metrics"]).T.round(3))
    st.write("Confusion matrix (rows = actual, columns = predicted)")
    st.dataframe(pd.DataFrame(meta["confusion_matrix"], index=meta["labels"], columns=meta["labels"]))
    tp = pd.read_csv(ROOT / "data" / "test_predictions.csv", parse_dates=["datetime"])
    last = tp[tp.datetime >= tp.datetime.max() - pd.Timedelta(days=7)].set_index("datetime")
    st.write("Actual vs predicted orders, last 7 days of the test period")
    st.line_chart(last[["orders", "pred_orders"]])
