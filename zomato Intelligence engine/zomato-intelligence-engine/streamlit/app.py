import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import joblib
import json

from scipy import stats

# =====================================================
# PAGE CONFIG
# =====================================================
st.set_page_config(
    page_title="Zomato Intelligence Engine",
    page_icon="🍕",
    layout="wide"
)

# =====================================================
# LOAD MODELS
# =====================================================
@st.cache_resource
def load_all():

    return {

        'delivery': joblib.load("../models/delivery_model.pkl"),

        'churn': joblib.load("../models/churn_model.pkl"),

        'le_w': joblib.load("../models/le_weather.pkl"),

        'le_t': joblib.load("../models/le_traffic.pkl"),

        'le_ty': joblib.load("../models/le_type.pkl"),

        'le_c': joblib.load("../models/le_city.pkl"),

        'le_cc': joblib.load("../models/le_city_churn.pkl"),

        'dm': json.load(
            open("../models/delivery_metrics.json")
        ),

        'cm': json.load(
            open("../models/churn_metrics.json")
        )
    }

models = load_all()

# =====================================================
# HEADER
# =====================================================
st.markdown(
    """
    <div style="
        background:#E23744;
        padding:20px;
        border-radius:10px;
        margin-bottom:20px;
    ">
        <h1 style="color:white;margin:0;">
            🍕 Zomato Intelligence Engine
        </h1>

        <p style="color:#FECACA;margin:0;">
            Delivery Time Prediction + Churn Prediction + A/B Testing
        </p>
    </div>
    """,
    unsafe_allow_html=True
)

# =====================================================
# KPI CARDS
# =====================================================
c1, c2, c3, c4 = st.columns(4)

c1.metric(
    "Delivery RMSE",
    f"{models['dm']['rmse']} min"
)

c2.metric(
    "Delivery MAE",
    f"{models['dm']['mae']} min"
)

c3.metric(
    "Churn AUC",
    models['cm']['auc_roc']
)

c4.metric(
    "Churn Rate",
    f"{models['cm']['churn_rate']*100:.1f}%"
)

st.markdown("---")

# =====================================================
# TABS
# =====================================================
tab1, tab2, tab3 = st.tabs([
    "🚚 Delivery ETA",
    "⚠️ Churn Risk",
    "📊 A/B Test"
])

# =====================================================
# TAB 1 — DELIVERY ETA
# =====================================================
with tab1:

    st.subheader("Predict Delivery Time")

    col1, col2, col3 = st.columns(3)

    # -----------------------------------------
    # COLUMN 1
    # -----------------------------------------
    with col1:

        dist = st.slider(
            "Distance (km)",
            0.5,
            12.0,
            3.5
        )

        prep = st.slider(
            "Prep Time (min)",
            5,
            45,
            20
        )

        weather = st.selectbox(
            "Weather",
            ["Clear", "Rain", "Fog", "Storm"],
            key="weather_box"
        )

    # -----------------------------------------
    # COLUMN 2
    # -----------------------------------------
    with col2:

        traffic = st.selectbox(
            "Traffic",
            ["Low", "Medium", "High", "Very High"],
            key="traffic_box"
        )

        hour = st.slider(
            "Order Hour",
            0,
            23,
            13
        )

        weekend = st.selectbox(
            "Day Type",
            [("Weekday", 0), ("Weekend", 1)],
            format_func=lambda x: x[0],
            key="weekend_box"
        )

    # -----------------------------------------
    # COLUMN 3
    # -----------------------------------------
    with col3:

        city = st.selectbox(
            "City",
            [
                "Mumbai",
                "Delhi",
                "Bangalore",
                "Hyderabad",
                "Chennai"
            ],
            key="delivery_city"
        )

        otype = st.selectbox(
            "Order Type",
            ["Food", "Grocery", "Medicine"],
            key="order_type_box"
        )

        order_val = st.number_input(
            "Order Value (INR)",
            50,
            5000,
            350
        )

    # -----------------------------------------
    # BUTTON
    # -----------------------------------------
    if st.button(
        "PREDICT ETA",
        type="primary",
        use_container_width=True
    ):

        w_enc = int(
            models['le_w'].transform([weather])[0]
        )

        t_enc = int(
            models['le_t'].transform([traffic])[0]
        )

        ty_enc = int(
            models['le_ty'].transform([otype])[0]
        )

        c_enc = int(
            models['le_c'].transform([city])[0]
        )

        X = pd.DataFrame([{

            'restaurant_dist': dist,

            'prep_time': prep,

            'weather_enc': w_enc,

            'traffic_enc': t_enc,

            'rider_rating': 4.2,

            'order_value': order_val,

            'is_weekend': weekend[1],

            'hour': hour,

            'type_enc': ty_enc,

            'city_enc': c_enc,

            'dist_x_traffic': dist * t_enc,

            'is_peak_hour': int(
                hour in [12,13,14,19,20,21]
            ),

            'is_bad_weather': int(
                weather in ['Rain','Storm']
            ),

            'speed_factor': (
                4.2 / (dist + 1)
            ),

            'order_size_bucket': (
                0 if order_val < 200
                else 1 if order_val < 500
                else 2 if order_val < 1000
                else 3
            )
        }])

        pred = float(
            models['delivery'].predict(X)[0]
        )

        st.success(
            f"Predicted ETA: {pred:.1f} minutes"
        )

        # Gauge Chart
        fig = go.Figure(
            go.Indicator(
                mode="gauge+number",
                value=pred,

                gauge={
                    "axis": {"range": [10, 90]},

                    "steps": [
                        {
                            "range": [10,30],
                            "color": "#D1FAE5"
                        },
                        {
                            "range": [30,50],
                            "color": "#FEF9C3"
                        },
                        {
                            "range": [50,90],
                            "color": "#FEE2E2"
                        }
                    ]
                },

                title={"text": "ETA Minutes"}
            )
        )

        fig.update_layout(height=300)

        st.plotly_chart(
            fig,
            use_container_width=True
        )

# =====================================================
# TAB 2 — CHURN RISK
# =====================================================
with tab2:

    st.subheader("Predict Customer Churn")

    col1, col2 = st.columns(2)

    # -----------------------------------------
    # COLUMN 1
    # -----------------------------------------
    with col1:

        freq = st.slider(
            "Orders per Month",
            0,
            30,
            5
        )

        days = st.slider(
            "Days Since Last Order",
            0,
            180,
            14
        )

        comp = st.number_input(
            "Complaints",
            0,
            10,
            0
        )

        late = st.number_input(
            "Late Deliveries",
            0,
            20,
            1
        )

    # -----------------------------------------
    # COLUMN 2
    # -----------------------------------------
    with col2:

        rating = st.slider(
            "Rating Given",
            1,
            5,
            4
        )

        months = st.slider(
            "Months Active",
            1,
            36,
            8
        )

        disc = st.slider(
            "Discount Usage",
            0.0,
            1.0,
            0.3
        )

        city2 = st.selectbox(
            "City",
            [
                "Mumbai",
                "Delhi",
                "Bangalore",
                "Hyderabad",
                "Chennai"
            ],
            key="churn_city"
        )

    # -----------------------------------------
    # BUTTON
    # -----------------------------------------
    if st.button(
        "PREDICT CHURN",
        type="primary",
        use_container_width=True
    ):

        c_enc2 = int(
            models['le_cc'].transform([city2])[0]
        )

        X2 = pd.DataFrame([{

            'order_frequency': freq,

            'days_since_last': days,

            'num_complaints': comp,

            'discount_used': disc,

            'rating_given': rating,

            'months_active': months,

            'late_deliveries': late,

            'order_value': 350,

            'city_enc': c_enc2,

            'recency_score': (
                1 / (days + 1)
            ),

            'loyalty_score': (
                months * freq
            ),

            'complaint_rate': (
                comp / (months + 1)
            ),

            'late_rate': (
                late / (freq + 1)
            ),

            'value_per_order': (
                350 / (freq + 1)
            )
        }])

        prob = float(
            models['churn'].predict_proba(X2)[0][1]
        )

        level = (
            "HIGH RISK"
            if prob > 0.6
            else "MEDIUM RISK"
            if prob > 0.3
            else "LOW RISK"
        )

        color = (
            "red"
            if prob > 0.6
            else "orange"
            if prob > 0.3
            else "green"
        )

        st.markdown(
            f"""
            <h2 style='color:{color};'>
                {level}
            </h2>

            <h3>
                Churn Probability: {prob*100:.2f}%
            </h3>
            """,
            unsafe_allow_html=True
        )

        if prob > 0.3:

            st.warning(
                "Suggested Action: Send retention coupon + personalized notification."
            )

# =====================================================
# TAB 3 — AB TESTING
# =====================================================
with tab3:

    st.subheader(
        "A/B Test Statistical Significance"
    )

    col1, col2 = st.columns(2)

    # -----------------------------------------
    # CONTROL
    # -----------------------------------------
    with col1:

        st.markdown("### Control Group")

        ctrl_n = st.number_input(
            "Sample Size",
            100,
            1000000,
            5000,
            key="ctrl_n"
        )

        ctrl_conv = st.number_input(
            "Conversions",
            0,
            1000000,
            1600,
            key="ctrl_conv"
        )

    # -----------------------------------------
    # TREATMENT
    # -----------------------------------------
    with col2:

        st.markdown("### Treatment Group")

        trt_n = st.number_input(
            "Sample Size ",
            100,
            1000000,
            5000,
            key="trt_n"
        )

        trt_conv = st.number_input(
            "Conversions ",
            0,
            1000000,
            1850,
            key="trt_conv"
        )

    # -----------------------------------------
    # BUTTON
    # -----------------------------------------
    if st.button(
        "RUN A/B TEST",
        type="primary",
        use_container_width=True
    ):

        ctrl_rate = ctrl_conv / ctrl_n

        trt_rate = trt_conv / trt_n

        lift = (
            (trt_rate - ctrl_rate)
            / ctrl_rate
        ) * 100

        pooled_p = (
            (ctrl_conv + trt_conv)
            /
            (ctrl_n + trt_n)
        )

        se = np.sqrt(
            pooled_p *
            (1-pooled_p) *
            (
                1/ctrl_n +
                1/trt_n
            )
        )

        z_score = (
            (trt_rate - ctrl_rate)
            / se
        )

        p_value = float(
            2 * (
                1 - stats.norm.cdf(abs(z_score))
            )
        )

        r1, r2, r3, r4 = st.columns(4)

        r1.metric(
            "Control Rate",
            f"{ctrl_rate*100:.2f}%"
        )

        r2.metric(
            "Treatment Rate",
            f"{trt_rate*100:.2f}%"
        )

        r3.metric(
            "Lift",
            f"{lift:+.2f}%"
        )

        r4.metric(
            "P-Value",
            f"{p_value:.6f}"
        )

        if p_value < 0.05 and lift > 0:

            st.success(
                f"SHIP IT 🚀 | Significant positive lift of {lift:.2f}%"
            )

        elif p_value < 0.05 and lift < 0:

            st.error(
                f"DO NOT SHIP ❌ | Negative impact of {lift:.2f}%"
            )

        else:

            st.warning(
                "NOT SIGNIFICANT ⚠️ | Need more samples"
            )