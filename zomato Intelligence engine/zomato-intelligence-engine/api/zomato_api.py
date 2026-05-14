from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from scipy import stats

import joblib
import json
import time
import numpy as np
import pandas as pd

# -----------------------------------
# FastAPI App
# -----------------------------------
app = FastAPI(
    title="Zomato Intelligence Engine API",
    version="1.0.0"
)

# -----------------------------------
# CORS
# -----------------------------------
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"]
)

# -----------------------------------
# Load Models
# -----------------------------------
delivery_model = joblib.load("../models/delivery_model.pkl")

churn_model = joblib.load("../models/churn_model.pkl")

le_weather = joblib.load("../models/le_weather.pkl")

le_traffic = joblib.load("../models/le_traffic.pkl")

le_type = joblib.load("../models/le_type.pkl")

le_city = joblib.load("../models/le_city.pkl")

le_city_churn = joblib.load("../models/le_city_churn.pkl")

# -----------------------------------
# Load Metrics
# -----------------------------------
del_metrics = json.load(
    open("../models/delivery_metrics.json")
)

churn_metrics = json.load(
    open("../models/churn_metrics.json")
)

# -----------------------------------
# Request Schemas
# -----------------------------------
class DeliveryRequest(BaseModel):

    restaurant_dist: float = Field(
        ...,
        ge=0.5,
        le=20,
        example=3.5
    )

    prep_time: int = Field(
        ...,
        ge=5,
        le=60,
        example=20
    )

    weather: str = Field(
        ...,
        example="Clear"
    )

    traffic: str = Field(
        ...,
        example="Medium"
    )

    rider_rating: float = Field(
        4.2,
        ge=1,
        le=5
    )

    order_value: float = Field(
        350,
        ge=0
    )

    order_type: str = Field(
        "Food"
    )

    is_weekend: int = Field(
        0
    )

    hour: int = Field(
        13,
        ge=0,
        le=23
    )

    city: str = Field(
        "Mumbai"
    )

# -----------------------------------
# Churn Request
# -----------------------------------
class ChurnRequest(BaseModel):

    order_frequency: int = Field(
        ...,
        ge=0,
        example=5
    )

    days_since_last: float = Field(
        ...,
        ge=0,
        example=14.0
    )

    num_complaints: int = Field(
        0,
        ge=0
    )

    discount_used: float = Field(
        0.3,
        ge=0,
        le=1
    )

    rating_given: int = Field(
        4,
        ge=1,
        le=5
    )

    months_active: int = Field(
        ...,
        ge=1,
        example=8
    )

    late_deliveries: int = Field(
        0,
        ge=0
    )

    order_value: float = Field(
        300,
        ge=0
    )

    city: str = Field(
        "Bangalore"
    )

# -----------------------------------
# AB Test Request
# -----------------------------------
class ABTestRequest(BaseModel):

    control_n: int = Field(
        ...,
        example=5000
    )

    control_conv: int = Field(
        ...,
        example=1600
    )

    treatment_n: int = Field(
        ...,
        example=5000
    )

    treatment_conv: int = Field(
        ...,
        example=1850
    )

# -----------------------------------
# Root Endpoint
# -----------------------------------
@app.get("/")
def root():

    return {
        "status": "running",
        "models": [
            "delivery",
            "churn",
            "ab_test"
        ],
        "delivery_rmse": del_metrics["rmse"],
        "churn_auc": churn_metrics["auc_roc"]
    }

# -----------------------------------
# Delivery Prediction Endpoint
# -----------------------------------
@app.post("/predict/delivery")
def predict_delivery(req: DeliveryRequest):

    start = time.time()

    try:

        w_enc = int(
            le_weather.transform([req.weather])[0]
        )

        t_enc = int(
            le_traffic.transform([req.traffic])[0]
        )

        ty_enc = int(
            le_type.transform([req.order_type])[0]
        )

        c_enc = int(
            le_city.transform([req.city])[0]
        )

    except ValueError as e:

        raise HTTPException(
            status_code=400,
            detail=f"Invalid value: {e}"
        )

    feats = pd.DataFrame([{

        'restaurant_dist': req.restaurant_dist,

        'prep_time': req.prep_time,

        'weather_enc': w_enc,

        'traffic_enc': t_enc,

        'rider_rating': req.rider_rating,

        'order_value': req.order_value,

        'is_weekend': req.is_weekend,

        'hour': req.hour,

        'type_enc': ty_enc,

        'city_enc': c_enc,

        'dist_x_traffic': req.restaurant_dist * t_enc,

        'is_peak_hour': int(
            req.hour in [12,13,14,19,20,21]
        ),

        'is_bad_weather': int(
            req.weather in ['Rain','Storm']
        ),

        'speed_factor': (
            req.rider_rating /
            (req.restaurant_dist + 1)
        ),

        'order_size_bucket': (
            0 if req.order_value < 200
            else 1 if req.order_value < 500
            else 2 if req.order_value < 1000
            else 3
        )
    }])

    pred = float(
        delivery_model.predict(feats)[0]
    )

    return {

        "predicted_minutes": round(pred, 1),

        "eta_range": f"{max(5,pred-5):.0f}-{pred+5:.0f} min",

        "latency_ms": round(
            (time.time()-start)*1000,
            2
        )
    }

# -----------------------------------
# Churn Prediction Endpoint
# -----------------------------------
@app.post("/predict/churn")
def predict_churn(req: ChurnRequest):

    start = time.time()

    try:

        c_enc = int(
            le_city_churn.transform([req.city])[0]
        )

    except ValueError as e:

        raise HTTPException(
            status_code=400,
            detail=f"Invalid city: {e}"
        )

    feats = pd.DataFrame([{

        'order_frequency': req.order_frequency,

        'days_since_last': req.days_since_last,

        'num_complaints': req.num_complaints,

        'discount_used': req.discount_used,

        'rating_given': req.rating_given,

        'months_active': req.months_active,

        'late_deliveries': req.late_deliveries,

        'order_value': req.order_value,

        'city_enc': c_enc,

        'recency_score': (
            1 / (req.days_since_last + 1)
        ),

        'loyalty_score': (
            req.months_active *
            req.order_frequency
        ),

        'complaint_rate': (
            req.num_complaints /
            (req.months_active + 1)
        ),

        'late_rate': (
            req.late_deliveries /
            (req.order_frequency + 1)
        ),

        'value_per_order': (
            req.order_value /
            (req.order_frequency + 1)
        )
    }])

    prob = float(
        churn_model.predict_proba(feats)[0][1]
    )

    label = (
        "HIGH"
        if prob > 0.6
        else "MEDIUM"
        if prob > 0.3
        else "LOW"
    )

    return {

        "churn_probability": round(prob, 4),

        "risk_level": label,

        "latency_ms": round(
            (time.time()-start)*1000,
            2
        )
    }

# -----------------------------------
# A/B Test Endpoint
# -----------------------------------
@app.post("/analyze/ab-test")
def analyze_ab_test(req: ABTestRequest):

    ctrl_rate = (
        req.control_conv /
        req.control_n
    )

    trt_rate = (
        req.treatment_conv /
        req.treatment_n
    )

    lift = (
        (trt_rate - ctrl_rate)
        / ctrl_rate
    ) * 100

    pooled_p = (
        (req.control_conv + req.treatment_conv)
        /
        (req.control_n + req.treatment_n)
    )

    se = np.sqrt(
        pooled_p *
        (1-pooled_p) *
        (
            1/req.control_n +
            1/req.treatment_n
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

    ci_margin = 1.96 * se

    return {

        "control_rate": round(
            ctrl_rate * 100,
            2
        ),

        "treatment_rate": round(
            trt_rate * 100,
            2
        ),

        "lift_pct": round(
            lift,
            2
        ),

        "z_score": round(
            z_score,
            4
        ),

        "p_value": round(
            p_value,
            6
        ),

        "significant": p_value < 0.05,

        "decision": (
            "SHIP"
            if p_value < 0.05 and lift > 0
            else "DO NOT SHIP"
        ),

        "ci_lower": round(
            (trt_rate - ctrl_rate - ci_margin) * 100,
            2
        ),

        "ci_upper": round(
            (trt_rate - ctrl_rate + ci_margin) * 100,
            2
        )
    }